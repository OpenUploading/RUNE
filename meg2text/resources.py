"""Locate release assets in a checkout or in the installed distribution."""
from pathlib import Path

_CHECKOUT = Path(__file__).resolve().parents[1]
SUMMARY = "experiments/report_20261113/corpus-means.json"
E3_HEAD = "experiments/joint_versions/primary/e3/joint_all/head-1e-06.npz"
DATA_ROOT = _CHECKOUT if (_CHECKOUT / SUMMARY).is_file() else Path(__file__).parent / "_data"
