# Reproduction

## Environment and inputs

Score verification requires Python 3.10+; readout fitting and score replay also use
NumPy and SciPy. The original training environment used Linux, Python 3.12.15 and
CUDA. Install the training dependencies from `reproduction/requirements.resolved.txt`.
Full training needs a GPU; the T5 implementation uses BF16.

```bash
python -m pip install -e ".[readout,dev]"
python -m pytest tests
python tools/recompute_corpus_means.py
```

Follow the [README preparation commands](../README.md#prepare-training-inputs).
The preparation wrapper uses the unchanged official LibriBrain100 recording
manifest pinned in [`vendor/PNPL`](../vendor/PNPL/README.md). RUNE retains MEG-XL's
word-window preprocessing and event-level split rules, then adds its own training
corrections, balanced readout and T5 fusion.
`reproduction.prepare_assets` downloads Subject 0 from both `pnpl/LibriBrain` and
`pnpl/LibriBrain2`, resolving the `pnpl/LibriBrain` revision once and recording it
in `assets/public-inputs.json`. The explicit 64-file training manifest in
`reproduction/broad-files.json` comes from `pnpl/LibriBrain2`, revision
`78443d024480c66bf340073c69bef50af8d1d335`, and `meg-xl-med-v2` from
`pnpl/MEG-XL`, revision `79838987b0fea6bd55bb9b4cccbe1e6f59e97362`.
The pretrained model is initialized using the compatible checkpoint: remove only
the unsupported `debug_nan_checks: false` metadata from its hyperparameters,
leaving all weight tensors unchanged. The asset command performs this conversion,
checks the MEG-XL and BioCodec SHA-256 digests, and downloads pinned T5 weights.
Default paths in [`backbone.yaml`](../reproduction/backbone.yaml) work without edits.
Preprocessing caches are generated locally under `outputs/cache`.
The HDF5 releases omit sensor orientations. Preparation downloads the public
Sherlock2 Subject 0/session 3 preprocessed FIF and extracts its 306 MEG channel
locations, orientations and coil types with MNE. Its SHA-256 is checked before
reading; the resulting sensor JSON is written into both data roots.

The paper uses public Subjects 0–32 for training and the official Subject 0
validation/test partitions, including the Sherlock half-session setting. The
public broad release is complete for Subjects 1–12, first-half for 13–22, and
first-quarter for 23–32. Input windows are 306 channels at 50 Hz, from −0.5 to
2.5 seconds around each onset, grouped in up to 50 consecutive words.

## Backbone and feature export

`vendor/MEG-XL` contains the official implementation based on upstream commit
`97da04171d22e8fe4822cfeb3047a57ecf86b318` with evaluation attention dropout
disabled and the loss temperature/bias optimized and checkpointed. Training uses
validation only.

`reproduction.prepare_targets` creates `target_embeddings.npz` containing the
complete vocabulary (`words`) and T5 embeddings (`target_embeddings`). It collects
annotation words from joint TRAIN and Subject 0 VAL/TEST, following the upstream
full-vocabulary convention; no VAL/TEST MEG is used to fit model parameters.
Each word uses frozen T5-large layer 12 with mean pooling excluding EOS. Target
generation and downstream T5 loading use the downloaded local weights.
The fixed candidate order is [`candidates.json`](../reproduction/candidates.json).

```bash
python -m reproduction.backbone --config reproduction/backbone.yaml \
  --targets assets/target_embeddings.npz --output outputs/backbone
python -m reproduction.backbone --config reproduction/backbone.yaml \
  --targets assets/target_embeddings.npz --export-checkpoint outputs/backbone/checkpoint_epoch02.pt \
  --split train --output outputs/train-export
```

Repeat export with `--split val` and `--split test` into separate directories,
using the same frozen checkpoint every time. Training runs up to 50 epochs with
patience 10 and a ReduceLROnPlateau schedule; the epoch-2 checkpoint it writes to
`checkpoint_epoch02.pt` is checkpoint A, used for the readout comparison, while
checkpoint B supplies the diagnostic similarity scores.

## E3: balanced linear readout

```bash
python -m reproduction.prepare_features --features outputs/train-export/features.npz --output outputs/train-linear
python -m reproduction.prepare_features --features outputs/val-export/features.npz --output outputs/val-linear
python -m reproduction.train_readout --train outputs/train-linear/readout.npz \
  --validation outputs/val-linear/readout.npz --output outputs/e3
```

Features are L2-normalized. E3 fits inverse-frequency weighted cross-entropy with
an unpenalized bias, solved in float64 with SciPy L-BFGS; regularization is
selected among `1e-6, 1e-5, 1e-4` by pooled class-balanced VAL Top-10 (ties select
the larger regularizer). The selected head from the reported run ships with the
repository for exact prediction replay.

## E14/E15: frozen T5 fusion

Prepare each split with its original group offsets and the selected E3 head:

```bash
python -m reproduction.prepare_features --features outputs/train-export/features.npz \
  --offsets outputs/train-export/group_offsets.npy --head outputs/e3/selected.npz --output outputs/train-t5
python -m reproduction.prepare_features --features outputs/val-export/features.npz \
  --offsets outputs/val-export/group_offsets.npy --head outputs/e3/selected.npz --output outputs/val-t5
python -m reproduction.train_t5 --train outputs/train-t5 --validation outputs/val-t5 \
  --weights assets/t5-large --arm self --output outputs/e15
```

Use T5-large revision `150ebc2c4b72291e770f58e6057481c8d2ed331a`. `self` selects
target-only memory (E15); `context` selects group memory (E14). Original grouped
features are normalized and multiplied by 32. The decoder stays frozen in eval
mode; two adapters and relative-position embeddings are trained for 30 epochs
with AdamW (learning rate 0.001, cosine minimum 1e-5, batch 256, clipping 5).
Matrix decay is 0.001 and bias decay zero. Initialization seed is 42 and shuffle
seed 4244. Checkpoints at epochs 1, 2, 5, 10, 20 and 30 are compared using the
four-corpus VAL mean; ties prefer the earlier epoch. Each nonnegative fusion
coefficient is fitted on TRAIN, never VAL or TEST. See [fusion replay](fusion.md).

Prepared T5 directories contain `context[G,50,1024]`, `lengths[G]`,
`target_rows[N,3]` (group, position, original row), `labels[N]`, `task_ids[N]`
and E3 logits `base[N,50]`, each as an NPY file. Task IDs follow Sherlock, TIMIT,
MOCHA-TIMIT and TheMoth. All feature groups must come from the same frozen encoder.

## TEST inference and scoring

The [README training and TEST commands](../README.md#train-e3-and-score-test)
cover both E3 and the T5-fused system. `python -m reproduction.evaluate` applies
a frozen selected checkpoint, saves `test-scores.npz` and `metrics.json`, and
reports the four-corpus Top-10 balanced accuracy. `rune score` independently
replays that NPZ. TEST evaluation never fits a readout or fusion coefficient.

## Ablations and diagnostics

`reproduction/reference` contains the implementations of
ridge (E2/E7), nonlinear residual (E6), RBF
Nystroem mapping (E8), recurrent context (E9), LayerNorm residual (E11), cross-layer
fusion (E12/E13), corpus readouts (E16/E17), temporal and spatial head variants.
The paper's appendix gives their individual settings and selection rules. These
modules accept tensors/features; E7 and cross-layer variants also require the
intermediate 2,048-dimensional features from the word head.

```bash
python tools/bootstrap_readout_intervals.py
python tools/readout_diagnostics.py
```

These scripts reproduce the paired intervals and candidate diagnostics using the
included score matrices. Diagnostics use TEST-informed analyses as specified in
the paper. The matched unmodified-code control's configuration and scores are in
[`official_control_20261122`](../experiments/official_control_20261122).
