"""Train the original T5 adapters on prepared grouped features; select using VAL."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from meg2text.metrics import four_corpus_score
from reproduction import t5_model
from reproduction.fusion import fit_train_alpha


class Dataset:
    def __init__(self, path):
        self.arrays = {n: np.load(Path(path) / f'{n}.npy', mmap_mode='r')
                       for n in ['context', 'lengths', 'target_rows', 'labels', 'task_ids', 'base']}
        self.labels = self.arrays['labels']

    def __len__(self):
        return len(self.labels)

    def batch(self, ids, device):
        g, p, _ = self.arrays['target_rows'][ids].T
        x = torch.as_tensor(np.array(self.arrays['context'][g]), device=device)
        lengths = torch.as_tensor(np.array(self.arrays['lengths'][g]), device=device)
        mask = torch.arange(50, device=device)[None, :] < lengths[:, None]
        return (x, torch.as_tensor(p, device=device), mask,
                torch.as_tensor(np.array(self.labels[ids]), device=device))


@torch.no_grad()
def predict(model, decoder, data, trie, arm, device):
    model.eval()
    result = []
    for lo in range(0, len(data), 256):
        x, p, mask, _ = data.batch(np.arange(lo, min(lo + 256, len(data))), device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result.append(model(x, p, mask, arm, decoder, trie).float().cpu().numpy())
    return np.concatenate(result).astype(np.float64)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True)
    p.add_argument('--validation', required=True)
    p.add_argument('--weights', required=True, help='Local pinned T5-large directory')
    p.add_argument('--arm', choices=['self', 'context'], default='self')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('T5 reproduction requires a CUDA GPU with BF16 support')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    words = json.loads(Path(__file__).with_name('candidates.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    trie = t5_model.build_trie(tokenizer, words)
    decoder = t5_model.load_decoder(args.weights).to(device)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = t5_model.Adapter().to(device)
    opt = torch.optim.AdamW([
        {'params': [v for v in model.parameters() if v.ndim > 1], 'weight_decay': .001},
        {'params': [v for v in model.parameters() if v.ndim == 1], 'weight_decay': 0.},
    ], lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)
    generator = torch.Generator(device='cpu').manual_seed(4244)
    train, val = Dataset(args.train), Dataset(args.validation)
    counts = np.bincount(train.labels, minlength=50)
    if len(counts) != 50 or np.any(counts == 0):
        raise ValueError('TRAIN must contain every candidate word')
    weights = torch.as_tensor(len(train) / (50 * counts), dtype=torch.float32, device=device)
    best = -float('inf')
    trials = []
    corpora = np.asarray(['Sherlock1', 'TIMIT', 'MOCHATIMIT', 'TheMoth'])[val.arrays['task_ids']]
    for epoch in range(1, 31):
        model.train()
        order = torch.randperm(len(train), generator=generator).numpy()
        for lo in range(0, len(order), 256):
            x, positions, mask, y = train.batch(order[lo:lo + 256], device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = t5_model.weighted_nll(model(x, positions, mask, args.arm, decoder, trie), y, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
        scheduler.step()
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'optimizer': opt.state_dict(),
                    'scheduler': scheduler.state_dict(), 'shuffle': generator.get_state()}, out / 'latest.pt')
        if epoch not in [1, 2, 5, 10, 20, 30]:
            continue
        lp_train = predict(model, decoder, train, trie, args.arm, device)
        alpha = fit_train_alpha(train.arrays['base'], lp_train, train.labels, split='TRAIN')['alpha']
        lp_val = predict(model, decoder, val, trie, args.arm, device)
        scores = val.arrays['base'] + alpha * (lp_val - lp_val.mean(1, keepdims=True))
        score = four_corpus_score(scores, val.labels, corpora, k=10)['four_corpus_mean']
        trials.append({'epoch': epoch, 'alpha': alpha, 'validation_mean': score})
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'alpha': alpha, 'arm': args.arm},
                   out / f'epoch-{epoch:02d}.pt')
        if score > best:
            best = score
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'alpha': alpha, 'arm': args.arm}, out / 'selected.pt')
        (out / 'selection.json').write_text(json.dumps(trials, indent=2) + '\n')
        print(trials[-1], flush=True)


if __name__ == '__main__':
    main()
