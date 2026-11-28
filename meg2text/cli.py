"""``meg2text`` command-line interface."""
from __future__ import annotations

import argparse
import sys

from . import __version__, results
from .metrics import CORPORA, CORPUS_NAMES


def _cmd_verify(args) -> int:
    summary = results.write_summary() if args.write else results.verify()
    print(results.format_report(summary))
    return 0


def _cmd_leaderboard(args) -> int:
    if args.format == "markdown":
        print(results.leaderboard_markdown(ablations=args.ablations))
        return 0
    rows = results.leaderboard(ablations=args.ablations)
    width = max(len(r["name"]) for r in rows)
    print(f"{'Method':{width}s}  " + "  ".join(f"{CORPUS_NAMES[c]:>11s}" for c in CORPORA) + "         Mean")
    for r in rows:
        cells = "  ".join(f"{100 * r['per_corpus'][c]:11.2f}" for c in CORPORA)
        print(f"{r['name']:{width}s}  {cells}  {100 * r['four_corpus_mean']:11.2f}")
    print("\nFixed 50-word Top-10 balanced accuracy (%), official Subject0 TEST; mean = equal weight over the four corpora.")
    return 0


def _cmd_score(args) -> int:
    import numpy as np

    from .metrics import four_corpus_score

    # Two archived schemas exist: `class_scores`/`candidate_words` from the joint
    # runs and `scores`/`vocabulary` from the matched control. Both are replayed
    # the same way: per-event candidate scores with the true word as a string.
    with np.load(args.scores, allow_pickle=False) as data:
        keys = set(data.files)
        score_key = "class_scores" if "class_scores" in keys else "scores"
        word_key = "candidate_words" if "candidate_words" in keys else "vocabulary"
        missing = {"target_word", "task", score_key, word_key} - keys
        if missing:
            raise SystemExit(f"{args.scores} lacks {sorted(missing)}")
        words = data[word_key].astype(str).tolist()
        targets = data["target_word"].astype(str)
        labels = np.asarray([words.index(w) for w in targets])
        result = four_corpus_score(data[score_key], labels, data["task"].astype(str), k=args.k)
    for corpus, value in result["per_corpus"].items():
        print(f"{CORPUS_NAMES.get(corpus, corpus):12s} {100 * value:.8f}%")
    print(f"{'Mean':12s} {100 * result['four_corpus_mean']:.8f}%")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rune", description=__doc__)
    parser.add_argument("--version", action="version", version=f"meg2text {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="recompute every reported mean from the archived TEST files")
    verify.add_argument("--write", action="store_true", help="regenerate the committed summary instead of checking it")
    verify.set_defaults(run=_cmd_verify)

    board = sub.add_parser("leaderboard", help="print the main results table")
    board.add_argument("--format", choices=("text", "markdown"), default="text")
    board.add_argument("--ablations", action="store_true", help="show ablation variants instead of the main comparison")
    board.set_defaults(run=_cmd_leaderboard)

    score = sub.add_parser("score", help="score an archived per-event score file (test-scores.npz)")
    score.add_argument("scores", help="path to an .npz with class_scores, target_word, candidate_words, task")
    score.add_argument("-k", type=int, default=10, help="Top-k (default: 10)")
    score.set_defaults(run=_cmd_score)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
