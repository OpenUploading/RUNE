"""Frozen T5 lexical readout; checkpoints contain only trainable adapters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import T5Config
from transformers.models.t5.modeling_t5 import T5ForConditionalGeneration, T5Stack


WIDTH = 1024
GROUP_SIZE = 50
LEGACY_KEY = "block.0.layer.1.EncDecAttention.relative_attention_bias.weight"


def load_decoder(weights: str | Path) -> T5Stack:
    """Load the pinned local T5-large decoder on CPU in BF16, without downloads.

    The caller owns the decoder, device placement, autocast and resource guard.
    Only the legacy key ignored by the installed official loader is excluded.
    """
    weights = Path(weights)
    config = T5Config.from_pretrained(str(weights), local_files_only=True)
    if (config.d_model, config.num_heads, config.vocab_size) != (1024, 16, 32128):
        raise ValueError("Expected the pinned T5-large configuration")
    if not config.tie_word_embeddings:
        raise ValueError("This readout requires T5's tied output embeddings")
    if (config.decoder_start_token_id, config.eos_token_id, config.pad_token_id) != (0, 1, 0):
        raise ValueError("Unexpected T5 special tokens")
    config.is_decoder = True
    config.is_encoder_decoder = False
    config.use_cache = False
    config.num_layers = config.num_decoder_layers
    if config.num_layers != 24:
        raise ValueError("Expected the pinned 24-layer decoder")

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        decoder = T5Stack(config)
    finally:
        torch.set_default_dtype(old_dtype)
    with safe_open(weights / "model.safetensors", framework="pt", device="cpu") as source:
        state = {
            key.removeprefix("decoder."): source.get_tensor(key).to(torch.bfloat16)
            for key in source.keys() if key.startswith("decoder.")
        }
        state["embed_tokens.weight"] = source.get_tensor("shared.weight").to(torch.bfloat16)
    if T5ForConditionalGeneration._keys_to_ignore_on_load_unexpected != ["decoder." + LEGACY_KEY]:
        raise RuntimeError("Installed official T5 loader ignore contract changed")
    if set(state) - set(decoder.state_dict()) != {LEGACY_KEY}:
        raise RuntimeError("Unexpected local decoder checkpoint keys")
    if tuple(state[LEGACY_KEY].shape) != (32, 16):
        raise RuntimeError("Unexpected legacy relative-bias shape")
    del state[LEGACY_KEY]
    decoder.load_state_dict(state, strict=True)
    decoder.requires_grad_(False)
    decoder.eval()
    return decoder


def build_trie(tokenizer, words: list[str]) -> dict:
    """Return JSON-compatible candidate paths and their three branching nodes.

    A leaf probability multiplies conditional probabilities over legal children.
    Deterministic edges contribute one; EOS keeps `it` distinct from `it's`.
    Candidate-owned prefixes are identical for every brain sample.
    """
    words = list(words)
    if len(words) != 50 or len(set(words)) != 50 or any(not isinstance(w, str) or not w for w in words):
        raise ValueError("Expected 50 unique nonempty candidate words")
    if (tokenizer.pad_token_id, tokenizer.eos_token_id) != (0, 1):
        raise ValueError("Unexpected tokenizer special tokens")
    paths = []
    for word in words:
        tokens = list(map(int, tokenizer.encode(word, add_special_tokens=False)))
        if not tokens or any(token <= 1 for token in tokens):
            raise ValueError(f"Invalid candidate tokenization: {word!r}")
        paths.append(tokens + [tokenizer.eos_token_id])
    if len(set(map(tuple, paths))) != 50:
        raise ValueError("Candidate token paths collide")
    children = {}
    for path in paths:
        for index, token in enumerate(path):
            children.setdefault(tuple(path[:index]), set()).add(token)
    prefixes = sorted(prefix for prefix, values in children.items() if len(values) > 1)
    if len(prefixes) != 3:
        raise ValueError(f"Expected exactly three branching prefixes, found {len(prefixes)}")
    branches = [dict(prefix=list(prefix), children=sorted(children[prefix])) for prefix in prefixes]
    branch_index = {prefix: index for index, prefix in enumerate(prefixes)}
    leaf_steps = []
    for path in paths:
        steps = []
        for index, token in enumerate(path):
            prefix = tuple(path[:index])
            if prefix in branch_index:
                node = branch_index[prefix]
                steps.append([node, branches[node]["children"].index(token)])
        if not steps:
            raise ValueError("A fixed-50 leaf must traverse a branching node")
        leaf_steps.append(steps)
    return dict(words=words, paths=paths, branches=branches, leaf_steps=leaf_steps,
                decoder_start_token_id=0, eos_token_id=1)


class Adapter(torch.nn.Module):
    """Two FP32 adapters and target-relative positions; no decoder is registered."""

    def __init__(self):
        super().__init__()
        self.memory = torch.nn.Sequential(torch.nn.LayerNorm(WIDTH), torch.nn.Linear(WIDTH, WIDTH))
        self.query = torch.nn.Sequential(torch.nn.LayerNorm(WIDTH), torch.nn.Linear(WIDTH, WIDTH))
        self.relative = torch.nn.Embedding(2 * GROUP_SIZE - 1, WIDTH)
        torch.nn.init.normal_(self.relative.weight, std=0.02)

    def forward(self, x, positions, valid_mask, arm, decoder, trie):
        """Return FP32 [B,50] normalized log probabilities.

        x is already row-L2-normalized and multiplied by 32 by the data layer.
        positions is [B] int64; valid_mask is [B,50] bool. Padding is ignored.
        The external decoder must stay frozen/eval, but autograd remains enabled.
        """
        if x.ndim != 3 or tuple(x.shape[1:]) != (GROUP_SIZE, WIDTH) or not len(x):
            raise ValueError("Expected nonempty x[B,50,1024]")
        if not x.is_floating_point():
            raise TypeError("Brain features must be floating point")
        if positions.shape != (len(x),) or positions.dtype != torch.long:
            raise ValueError("Expected positions[B] int64")
        if valid_mask.shape != x.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("Expected valid_mask[B,50] bool")
        if positions.device != x.device or valid_mask.device != x.device:
            raise ValueError("Features, positions and mask must share a device")
        if arm not in ("context", "self"):
            raise ValueError("arm must be 'context' or 'self'")
        if decoder.training or any(parameter.requires_grad for parameter in decoder.parameters()):
            raise RuntimeError("Decoder must remain frozen and in eval mode")
        if int(decoder.config.d_model) != WIDTH or not decoder.config.tie_word_embeddings:
            raise ValueError("Decoder width/tied-output contract differs")
        if bool(((positions < 0) | (positions >= GROUP_SIZE)).any()):
            raise ValueError("Target position outside its original group")
        rows = torch.arange(len(x), device=x.device)
        if not bool(valid_mask[rows, positions].all()):
            raise ValueError("A target cannot be padding")

        # Mask before normalization so even NaN padding cannot contaminate attention.
        x = torch.where(valid_mask.unsqueeze(-1), x, torch.zeros((), dtype=x.dtype, device=x.device))
        if not bool(torch.isfinite(x).all()):
            raise ValueError("Nonfinite valid brain feature")
        target = x[rows, positions]
        relative = torch.arange(GROUP_SIZE, device=x.device)[None, :] - positions[:, None] + GROUP_SIZE - 1
        memory = self.memory(x) + self.relative(relative)
        query = self.query(target)
        attention_mask = valid_mask
        if arm == "self":
            attention_mask = torch.arange(GROUP_SIZE, device=x.device)[None, :] == positions[:, None]
        dtype = decoder.embed_tokens.weight.dtype
        node_logp = []
        for branch in trie["branches"]:
            tokens = torch.tensor([trie["decoder_start_token_id"], *branch["prefix"]],
                                  dtype=torch.long, device=x.device).expand(len(x), -1)
            embeddings = decoder.embed_tokens(tokens).clone()
            embeddings[:, 0] = embeddings[:, 0] + query
            hidden = decoder(inputs_embeds=embeddings, encoder_hidden_states=memory.to(dtype),
                             encoder_attention_mask=attention_mask.long(), use_cache=False,
                             return_dict=True).last_hidden_state[:, -1]
            logits = (hidden * WIDTH ** -0.5) @ decoder.embed_tokens.weight[branch["children"]].T
            node_logp.append(torch.log_softmax(logits.float(), dim=-1))
        leaves = [torch.stack([node_logp[node][:, child] for node, child in steps], dim=0).sum(0)
                  for steps in trie["leaf_steps"]]
        return torch.stack(leaves, dim=1)


def weighted_nll(log_p, labels, class_weights):
    """Full-TRAIN class weights, divided by batch size (not sum of batch weights)."""
    if log_p.ndim != 2 or log_p.shape[1] != 50 or not len(log_p):
        raise ValueError("Expected nonempty log_p[B,50]")
    if labels.shape != (len(log_p),) or labels.dtype != torch.long or class_weights.shape != (50,):
        raise ValueError("Expected labels[B] int64 and class_weights[50]")
    if labels.device != log_p.device or class_weights.device != log_p.device:
        raise ValueError("Scores, labels and weights must share a device")
    if bool(((labels < 0) | (labels >= 50)).any()):
        raise ValueError("Label outside fixed-50 vocabulary")
    if not bool(torch.isfinite(class_weights).all()) or not bool((class_weights > 0).all()):
        raise ValueError("Full-TRAIN class weights must be positive and finite")
    selected = log_p.gather(1, labels[:, None]).squeeze(1).float()
    return -(selected * class_weights[labels].float()).sum() / len(log_p)


def parameter_fingerprint(module: torch.nn.Module) -> str:
    """SHA256 over every named parameter/buffer; call at checkpoints, not per step."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        digest.update(memoryview(data))
    return digest.hexdigest()
