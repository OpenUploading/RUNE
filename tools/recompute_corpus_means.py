"""Recompute equal-weight corpus means from archived TEST JSON (stdlib only).

This changes reporting, not the archived checkpoints or their selection rules.
Run without arguments to verify the committed summary; --write regenerates it.
The logic lives in ``meg2text.results``; this entry point works from a plain
checkout without installing the package.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meg2text import results  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    summary = results.write_summary() if args.write else results.verify()
    print(results.format_report(summary))


if __name__ == "__main__":
    main()
