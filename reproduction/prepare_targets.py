"""Generate the full annotation vocabulary and layer-12 T5 word targets locally."""
import argparse
from collections import Counter
from pathlib import Path
import sys

from reproduction.backbone import ROOT, dataset_options


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from transformers import T5EncoderModel, T5Tokenizer
    sys.path.insert(0, str(ROOT / 'vendor/MEG-XL'))
    from brainstorm.data.libribrain100_word_aligned_dataset import LibriBrain100WordAlignedDataset

    cfg = OmegaConf.load(a.config)
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    counts = Counter()
    for split in ['train', 'val', 'test']:
        dataset = LibriBrain100WordAlignedDataset(split=split,
            subjects=None if split == 'train' else ['sub-0'],
            allow_incomplete_segments=split != 'train', **dataset_options(cfg))
        try:
            for r, g in dataset.segment_index:
                counts.update(w['word'] for w in dataset.word_groups[r][g])
        finally:
            dataset.close()
    words = [w for w, _ in counts.most_common()]
    if not words:
        raise ValueError('No annotation vocabulary found')
    tokenizer = T5Tokenizer.from_pretrained(a.weights, local_files_only=True)
    model = T5EncoderModel.from_pretrained(a.weights, local_files_only=True).to(cfg.device).eval()
    vectors = []
    with torch.no_grad():
        for word in words:
            tokens = tokenizer(word.lower(), return_tensors='pt', padding=True)
            tokens = {k: v.to(cfg.device) for k, v in tokens.items()}
            hidden = model(**tokens, output_hidden_states=True).hidden_states[cfg.t5.layer]
            vectors.append(hidden[:, :-1, :].mean(dim=1).float().cpu().numpy())
    embeddings = np.concatenate(vectors)
    if embeddings.shape != (len(words), 1024) or not np.isfinite(embeddings).all():
        raise ValueError('Invalid target embeddings')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, words=np.asarray(words, dtype=str), target_embeddings=embeddings)
    print(f'Saved {len(words)} word targets to {output}')


if __name__ == '__main__':
    main()
