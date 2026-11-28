# Matched control: unmodified upstream MEG-XL

This directory holds the result of one run with the unmodified upstream MEG-XL
word-classification code, on the same public data and configuration as our
corrected pipeline. It separates the effect of our two code repairs from the
readout change.

| Four-corpus Top-10 balanced accuracy | Mean |
|---|---:|
| Unmodified upstream, original evaluation dropout | **53.04%** |
| Our corrected implementation, same data and schedule | 60.21% |
| Difference | +7.17 pp |

Per corpus: Sherlock 57.53%, TIMIT 51.51%, MOCHA-TIMIT 59.48%, TheMoth 43.65%.
Both runs use the public Subjects 0–32 training data, the official Subject 0
validation/test partitions, the same pretrained initialisation and seed 42, and
the two-epoch checkpoint selected by the same validation rule. The metric is
Top-10 balanced accuracy among the 50 fixed candidate words, averaged with equal
weight over the four corpora.

The repairs are: attention dropout is disabled at evaluation, and the SigLIP loss
temperature and bias are optimised and saved. This control keeps both at their
upstream behaviour, so the difference measures their combined effect in one run
rather than either repair alone.

## Files

| File | Contents |
|---|---|
| `result.json` | Reported per-corpus and mean accuracies, selected epoch, seeds |
| `test-scores.npz` | Per-event 50-way scores, candidate words, targets and corpora |
| `plan.json` | Model, data and training configuration of the control run |

Replay the scores independently:

```bash
python -m pip install -e ".[readout]"
rune score experiments/official_control_20261122/test-scores.npz
```

Expected mean: 53.04301607%.
