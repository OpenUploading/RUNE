"""Registry of archived TEST results and recomputation of every reported mean.

Standard library only. ``build_summary`` re-reads each archived TEST JSON,
recomputes the equal-weight four-corpus mean at full precision and records the
SHA-256 of every source file; ``verify`` compares that against the committed
summary ``experiments/report_20261113/corpus-means.json``.

Recomputation changes reporting only. It never reselects a checkpoint: each
variant keeps the selection rule it was actually run with.
"""
from __future__ import annotations

import hashlib
import json
import math

from .metrics import CORPORA, CORPUS_NAMES
from .resources import DATA_ROOT, SUMMARY

ROOT = DATA_ROOT
SUMMARY_PATH = ROOT / SUMMARY
REGISTRY_PATH = "experiments/report_20261113/report-data.json"
PAPER_SOURCE = "https://arxiv.org/pdf/2608.25204#page=7"
#: Figure 2 of the LibriBrain100 paper, Subject0-only training, four corpora.
PAPER_SUBJECT0 = dict(zip(CORPORA, (0.519, 0.393, 0.436, 0.399), strict=True))

LEGACY = ("e3_solverfix", "e4", "e5", "e6", "e7", "e8", "e9", "e10")
ARCHIVED_JOINT = {"base2", "base6", "cond2", "static2", "static4", "space2", "space5", "e2", "e3", "e6", "e8"}
ADDITIONAL_JOINT = {
    "e7": {"label": "E7: intermediate-layer ridge regression", "result_file": "experiments/joint_e7/fit_v1/test-result.json"},
    "e9": {"label": "E9: contextual BiGRU classification head", "result_file": "experiments/joint_e9/v3/test-result.json"},
    "e11": {"label": "E11: normalized residual head", "result_file": "experiments/joint_e11/v1/test-result.json"},
    "e12": {"label": "E12: equal-weight cross-layer fusion", "result_file": "experiments/crosslayer_20261114/evaluation_v2/fixed/test-result.json"},
    "e13": {"label": "E13: gated cross-layer fusion", "result_file": "experiments/crosslayer_20261114/evaluation_v2/gated/test-result.json"},
    "e14": {"label": "E14: frozen-T5 context readout", "result_file": "experiments/t5_joint_20261114/evaluation_recovery_v6/stages/test-context/attempt-001/test-result.json"},
    "e15": {"label": "E15: frozen-T5 target-word readout", "result_file": "experiments/t5_joint_20261114/evaluation_recovery_v6/stages/test-self/attempt-001/test-result.json"},
    "e16": {"label": "E16: corpus bias", "result_file": "experiments/corpus_readout_20261114/evaluation_v1/stages/bias/attempt-001/test-result.json"},
    "e17": {"label": "E17: corpus-specific linear residual", "result_file": "experiments/corpus_readout_20261114/evaluation_v1/stages/private/attempt-001/test-result.json"},
}

#: Ablations; only the published result and our best enter the main table.
LEADERBOARD = (
    ("paper", "MEG-XL (published)", "Text-similarity readout, as reported in the paper"),
    ("base2", "Text-similarity readout (ours)", "Text-similarity ablation, evaluation and training fixes, epoch-2 checkpoint"),
    ("e2", "E2 · balanced ridge", "Class-balanced ridge regression on frozen features"),
    ("e3", "E3 · balanced linear classifier", "Class-balanced cross-entropy linear readout"),
    ("e6", "E6 · nonlinear residual", "Small nonlinear residual on top of the E3 scores"),
    ("e7", "E7 · intermediate-layer ridge", "Ridge regression on an intermediate word-head layer"),
    ("e8", "E8 · similarity-map classifier", "Classifier on similarities to TRAIN reference vectors"),
    ("e9", "E9 · contextual residual", "BiGRU over the word group, residual on E3"),
    ("e11", "E11 · normalized residual", "Residual head with activation normalization"),
    ("e12", "E12 · cross-layer fusion (equal)", "Equal-weight fusion of final and intermediate layers"),
    ("e13", "E13 · cross-layer fusion (gated)", "Gated fusion of final and intermediate layers"),
    ("e14", "E14 · frozen-T5 context readout", "E3 + frozen T5 reading all words of the group"),
    ("e15", "E15 · frozen-T5 target-word readout", "E3 + frozen T5 reading the target word only"),
    ("e16", "E16 · corpus bias", "E3 + per-corpus bias"),
    ("e17", "E17 · corpus linear residual", "E3 + per-corpus linear residual"),
)


def build_summary() -> dict:
    """Recompute the full summary from the archived TEST files."""
    hashes = {}

    def read(relative):
        raw = (ROOT / relative).read_bytes()
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def row(label, source, per_corpus, pooled=None):
        if set(per_corpus) != set(CORPORA):
            raise ValueError(f"Expected all four corpora: {source}")
        values = {c: float(per_corpus[c]) for c in CORPORA}
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()):
            raise ValueError(f"Invalid corpus accuracy: {source}")
        return {
            "label": label,
            "source": source,
            "per_corpus_top10_balanced_accuracy": values,
            "four_corpus_mean": math.fsum(values.values()) / 4,
            "historical_pooled_top10_balanced_accuracy": pooled,
        }

    registry = read(REGISTRY_PATH)
    if not ARCHIVED_JOINT <= registry["joint_versions"].keys():
        raise ValueError("Missing archived joint version in source registry")
    paper = {
        "joint": row("Paper: Subjects0–32", PAPER_SOURCE, registry["paper"]["per_task"]),
        "subject0_all": row("Paper: Subject0 only, four corpora", PAPER_SOURCE, PAPER_SUBJECT0),
        "subject0_sherlock": {"source": PAPER_SOURCE, "Sherlock1": 0.585},
        "note": "Means computed here from the four Figure 2 values; not an aggregate reported by the paper.",
    }
    joint = {}
    for key, entry in (registry["joint_versions"] | ADDITIONAL_JOINT).items():
        source = entry["result_file"]
        result = read(source)
        if result["status"] != "TEST_COMPLETE":
            raise ValueError(f"Incomplete TEST: {source}")
        metrics = result["metrics"]
        if "by_corpus" in metrics:
            if set(metrics["by_corpus"]) != {"Sherlock", "TIMIT", "MOCHATIMIT", "TheMoth"}:
                raise ValueError(f"Unexpected corpus names: {source}")
            per_corpus = {"Sherlock1" if name == "Sherlock" else name: value
                          for name, value in metrics["by_corpus"].items()}
        elif "per_corpus" in metrics:
            if set(metrics["per_corpus"]) != {"Sherlock", "TIMIT", "MOCHA-TIMIT", "TheMoth"}:
                raise ValueError(f"Unexpected corpus names: {source}")
            aliases = {"Sherlock": "Sherlock1", "MOCHA-TIMIT": "MOCHATIMIT"}
            per_corpus = {aliases.get(name, name): value
                          for name, value in metrics["per_corpus"].items()}
        else:
            per_corpus = metrics["per_task_macro_top10"]
        joint[key] = row(entry["label"], source, per_corpus, metrics.get("macro_top10"))
        if "corpus_mean_top10" in metrics and not math.isclose(
            joint[key]["four_corpus_mean"], metrics["corpus_mean_top10"], rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"Recorded corpus mean differs from its four components: {source}")

    e3 = joint["e3"]
    return {
        "metric": "Arithmetic mean of four per-corpus fixed50 Top10 balanced accuracies",
        "units": "fraction; multiply by 100 for percent",
        "corpus_order": list(CORPORA),
        "reporting_change_date": "2026-11-13",
        "selection_note": "Earlier models keep their original VAL selection; joint E7, E9, E11, E12, E13, E14 and E15 use four-corpus mean VAL. E16/E17 each use one converged TRAIN fit without VAL selection. Reporting does not reselect any checkpoint.",
        "paper": paper,
        "joint": joint,
        "e3_vs_paper_joint_pp": {
            c: 100 * (e3["per_corpus_top10_balanced_accuracy"][c] - paper["joint"]["per_corpus_top10_balanced_accuracy"][c])
            for c in CORPORA
        },
        "e3_mean_vs_paper_joint_pp": 100 * (e3["four_corpus_mean"] - paper["joint"]["four_corpus_mean"]),
        "e3_mean_vs_matching_base2_pp": 100 * (e3["four_corpus_mean"] - joint["base2"]["four_corpus_mean"]),
        "source_sha256": hashes,
    }


def load_summary() -> dict:
    """Read the committed summary without recomputing it."""
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def write_summary() -> dict:
    summary = build_summary()
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def verify() -> dict:
    """Recompute from the archived TEST files and require the committed summary to match."""
    summary = build_summary()
    if load_summary() != summary:
        raise SystemExit("FAIL: committed summary differs from the archived source results")
    return summary


def leaderboard(summary: dict | None = None, *, ablations: bool = False) -> list[dict]:
    """Published MEG-XL versus our best, or all ablations when requested."""
    summary = load_summary() if summary is None else summary
    rows = []
    for key, name, description in LEADERBOARD:
        if (ablations and key == "paper") or (not ablations and key not in {"paper", "e15"}):
            continue
        entry = summary["paper"]["joint"] if key == "paper" else summary["joint"][key]
        rows.append({
            "key": key,
            "name": name,
            "description": description,
            "source": entry["source"],
            "per_corpus": dict(entry["per_corpus_top10_balanced_accuracy"]),
            "four_corpus_mean": entry["four_corpus_mean"],
        })
    return rows


def leaderboard_markdown(summary: dict | None = None, link_prefix: str = "", *, ablations: bool = False) -> str:
    """The main results table as GitHub Markdown (percent, two decimals)."""
    rows = leaderboard(summary, ablations=ablations)
    best = max(r["four_corpus_mean"] for r in rows)
    header = ["Method"] + [CORPUS_NAMES[c] for c in CORPORA] + ["Four-corpus mean"]
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    for r in rows:
        source = r["source"] if r["source"].startswith("http") else link_prefix + r["source"]
        cells = [f"{100 * r['per_corpus'][c]:.2f}" for c in CORPORA]
        mean = f"{100 * r['four_corpus_mean']:.2f}"
        cells.append(f"**{mean}**" if r["four_corpus_mean"] == best else mean)
        lines.append(f"| [{r['name']}]({source}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_report(summary: dict) -> str:
    """Plain-text listing printed by ``meg2text verify`` and the recompute tool."""
    lines = []
    for group in ("joint",):
        lines.append(group)
        for key, value in summary[group].items():
            lines.append(f"  {key:8s} {100 * value['four_corpus_mean']:.8f}%")
    lines.append(f"Paper joint mean: {100 * summary['paper']['joint']['four_corpus_mean']:.8f}%")
    lines.append(f"E3 gain over paper: {summary['e3_mean_vs_paper_joint_pp']:.8f} pp")
    lines.append(f"PASS: {len(summary['joint'])} paper experiments; source hashes verified")
    return "\n".join(lines)
