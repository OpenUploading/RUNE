# Fusion replay

The full system uses target-only T5 memory. Across the 3,172 fixed-vocabulary TEST events,
seven recovered hits contribute 0.291286 percentage points and three lost hits subtract
0.147129 points, giving a net improvement of 0.144157 points over the E3 readout.
Group-memory fusion recovers one hit and loses one, for a net 0.019248 points.

Fusion centers each event's decoder log probabilities and adds them to E3 logits,
scaled by a nonnegative coefficient fitted on TRAIN. The implementation is
[`reproduction/fusion.py`](../reproduction/fusion.py); the full-system per-corpus
results are in [`test-result.json`](../experiments/t5_joint_20261114/evaluation_recovery_v6/stages/test-self/attempt-001/test-result.json).
