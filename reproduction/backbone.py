"""Joint MEG-XL training and feature export using the corrected implementation."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def dataset_options(cfg):
    return dict(data_root=list(cfg.data.root), tasks=None, sessions=None,
        segment_length=cfg.data.segment_length, subsegment_duration=cfg.data.subsegment_duration,
        words_per_segment=cfg.data.words_per_segment, window_onset_offset=cfg.data.window_onset_offset,
        cache_dir=cfg.data.cache_dir, l_freq=cfg.data.l_freq, h_freq=cfg.data.h_freq,
        target_sfreq=cfg.data.target_sfreq, max_channel_dim=cfg.data.max_channel_dim,
        include_competition_serialised=True, sherlock1_session11_half_train=True)


def require_vocabulary(dataset, word_to_idx):
    missing = {w['word'] for r, g in dataset.segment_index
               for w in dataset.word_groups[r][g] if w['word'] not in word_to_idx}
    if missing:
        raise ValueError(f'Target vocabulary misses {len(missing)} words; regenerate targets with this configuration')
    if not len(dataset):
        raise ValueError('Empty dataset; check downloaded recordings and split configuration')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--targets', required=True, help='Official target_embeddings.npz: words, target_embeddings')
    p.add_argument('--output', required=True)
    p.add_argument('--export-checkpoint', help='Export features using a trained joint checkpoint instead of training')
    p.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    args = p.parse_args()
    os.environ['WANDB_MODE'] = 'disabled'
    sys.path.insert(0, str(ROOT / 'vendor/MEG-XL'))
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    import brainstorm.evaluate_criss_cross_word_classification as official
    cfg = OmegaConf.load(args.config)
    for path in [args.targets, cfg.model.tokenizer_checkpoint, cfg.model.criss_cross_checkpoint,
                 *cfg.data.root, *([args.export_checkpoint] if args.export_checkpoint else [])]:
        if not Path(path).exists():
            raise FileNotFoundError(path)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg.logging.save_dir = str(out)
    cfg.evaluation.validation_only = True
    cfg.evaluation.primary_metric = 'balanced_top10_accuracy_datafit50'
    cfg.evaluation.retrieval_set_sizes = []
    cfg.evaluation.k_values = [10]
    cfg.evaluation.ovmi_sets = []
    cfg.evaluation.named_retrieval_sets = {'datafit50': list(cfg.evaluation.named_retrieval_sets.datafit50)}
    cfg.loss.parameter_lr = .001
    common = dataset_options(cfg)
    Dataset = official.get_dataset_class('libribrain100')
    train_full = Dataset(split='train', subjects=None, allow_incomplete_segments=False, **common)
    train, _ = torch.utils.data.random_split(train_full, [len(train_full), 0], generator=torch.Generator().manual_seed(cfg.seed))
    subjects = official.build_subject_to_idx(train)
    with np.load(args.targets, allow_pickle=False) as data:
        words = data['words'].astype(str).tolist()
        targets = torch.from_numpy(data['target_embeddings'].copy()).to(cfg.device)
    word_to_idx = {w: i for i, w in enumerate(words)}
    if len(word_to_idx) != len(words) or targets.shape != (len(words), 1024) or not torch.isfinite(targets).all():
        raise ValueError('Targets must contain unique words and finite [vocabulary, 1024] embeddings')
    require_vocabulary(train_full, word_to_idx)
    identity = dict(subject_to_idx=subjects, words=words)
    if args.export_checkpoint:
        manifest = Path(args.export_checkpoint).parent / 'input-identity.json'
        if not manifest.exists() or json.loads(manifest.read_text()) != identity:
            raise ValueError('Export data roots or vocabulary differ from training; use the original configuration and targets')
    (out / 'input-identity.json').write_text(json.dumps(identity), encoding='utf-8')
    candidates = official._build_named_retrieval_sets(cfg.evaluation.named_retrieval_sets, word_to_idx)
    if len(candidates.get('datafit50', [])) != 50:
        raise ValueError('Target vocabulary must cover all 50 evaluation candidates')
    collate = official.create_word_level_collate_fn(word_to_idx, subject_to_idx=subjects)
    official.pl.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision('medium')
    tokenizer = official.load_tokenizer(cfg.model.tokenizer_checkpoint, 'cpu')
    model = official.load_criss_cross_model(cfg.model.criss_cross_checkpoint, tokenizer, 'cpu').to(cfg.device)
    head = official.CrissCrossWordEmbeddingExtractor(num_channels=cfg.data.max_channel_dim,
        latent_dim=model.latent_dim, embed_dim=cfg.model.word_mlp.embed_dim,
        hidden_dim=cfg.model.word_mlp.hidden_dim, dropout=cfg.model.word_mlp.dropout,
        use_subject_film=True, num_subjects=len(subjects),
        subject_embedding_dim=cfg.model.word_mlp.subject_embedding_dim).to(cfg.device)
    kw = dict(batch_size=cfg.training.batch_size, num_workers=cfg.training.num_workers,
              pin_memory=cfg.training.pin_memory, collate_fn=collate)
    official.save_target_embeddings_npz(out, words, targets)
    (out / 'config.yaml').write_text(OmegaConf.to_yaml(cfg), encoding='utf-8')
    if args.export_checkpoint:
        state = torch.load(args.export_checkpoint, map_location=cfg.device, weights_only=False)
        official._load_model_state_dict(model, state['criss_cross_state_dict'])
        head.load_state_dict(state['word_mlp_state_dict'])
        criterion = official.SigLipLoss(norm_kind=cfg.loss.norm_kind, temperature=cfg.loss.temperature,
                                       bias=cfg.loss.bias, reduction=cfg.loss.reduction).to(cfg.device)
        criterion.load_state_dict(state['criterion_state_dict'])
        dataset = train_full if args.split == 'train' else Dataset(split=args.split, subjects=['sub-0'], allow_incomplete_segments=True, **common)
        require_vocabulary(dataset, word_to_idx)
        kw['batch_size'] = 1
        loader = torch.utils.data.DataLoader(dataset, shuffle=False, **kw)
        official.save_prediction_embeddings_npz(out / 'features.npz', model, head, loader, targets, criterion, cfg.device)
        offsets = np.r_[0, np.cumsum([len(dataset.word_groups[r][g]) for r,g in dataset.segment_index])]
        with np.load(out / 'features.npz', allow_pickle=False) as exported:
            if len(exported['predicted_embeddings']) != offsets[-1]:
                raise ValueError('Exported rows do not match original word groups')
        np.save(out / 'group_offsets.npy', offsets)
        return
    val = Dataset(split='val', subjects=['sub-0'], allow_incomplete_segments=True, **common)
    require_vocabulary(val, word_to_idx)
    train_loader = torch.utils.data.DataLoader(train, shuffle=True, **kw)
    val_loader = torch.utils.data.DataLoader(val, shuffle=False, **kw)
    subsets = official._create_eval_subset_loaders(val, **kw)
    official.wandb.init(mode='disabled', config=OmegaConf.to_container(cfg, resolve=True))
    official.train_and_evaluate(model, head, train_loader, val_loader, None, targets, cfg, cfg.device,
        val_subset_loaders=subsets, test_subset_loaders={}, named_retrieval_sets=candidates,
        subject_to_idx=subjects, vocab_words=words)
    official.wandb.finish()


if __name__ == '__main__':
    main()
