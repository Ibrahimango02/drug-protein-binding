"""Decide whether the ranking differences between models are real or noise.

Run:  python scripts/compare_rankings.py

Why this exists. The M3 entry first reported that the MLP "has the best
Spearman" on the protein-generalisation splits. The margin on
`protein_cluster` was 0.017 over the entity-mean baseline, with a seed spread
of 0.008 and no interval computed for any Spearman value anywhere. Highest as
measured is not the same as better, and this project's entire argument is about
not letting that slide.

Method:

  * Every model's test predictions were saved during the M2 and M3 runs, so
    nothing is refitted here.
  * PAIRED bootstrap: each resample draws test pairs once and scores both
    models on the same draw. The models share a test set, so resampling them
    independently would invent variation and widen the interval for nothing.
  * The MLP is not deterministic, so each resample also draws one of its five
    seeds. The resulting interval covers sampling noise AND seed noise, which
    is the honest answer to "is this model better".

An interval that contains zero means the comparison is unresolved at this test
size, not that the models are equal.

Writes docs/assets/ranking_comparison.json and docs/assets/ranking_comparison.md.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

ASSETS = REPO_ROOT / "docs" / "assets"
M2_PRED = ASSETS / "m2_predictions.npz"
M3_PRED = ASSETS / "m3_predictions.npz"
OUT_JSON = ASSETS / "ranking_comparison.json"
OUT_MD = ASSETS / "ranking_comparison.md"

RESAMPLES = 2000
SPLIT_ORDER = (
    "random",
    "new_drug",
    "new_protein",
    "scaffold",
    "protein_cluster",
    "both_new",
)
#: (a, b) pairs to test, read as "is a better than b at ranking?"
COMPARISONS = (
    ("mlp", "entity_mean"),
    ("mlp", "nearest_neighbour"),
    ("nearest_neighbour", "entity_mean"),
)


def main() -> int:
    import numpy as np

    from dpb.metrics import bootstrap_metric_ci, robust_difference, spearman

    for path, hint in ((M2_PRED, "run_baselines.py"), (M3_PRED, "run_mlp.py")):
        if not path.exists():
            print(f"{path} not found. Run scripts/{hint} first.", file=sys.stderr)
            return 1

    m2 = np.load(M2_PRED)
    m3 = np.load(M3_PRED)

    intervals, comparisons = [], []
    for kind in SPLIT_ORDER:
        y = m2[f"{kind}|y_true"]
        assert np.allclose(y, m3[f"{kind}|y_true"]), (
            f"{kind}: M2 and M3 scored different test sets"
        )
        seeds = sorted(k for k in m3.files if k.startswith(f"{kind}|mlp|seed"))
        predictions = {
            "entity_mean": m2[f"{kind}|entity_mean"],
            "nearest_neighbour": m2[f"{kind}|nearest_neighbour"],
            "mlp": [m3[k] for k in seeds],
        }

        for name, pred in predictions.items():
            if isinstance(pred, list):
                # per-seed point estimates, plus an interval pooling the seeds
                values = [spearman(y, p) for p in pred]
                lo, hi = _pooled_ci(y, pred, spearman, RESAMPLES)
                point = float(np.mean(values))
            else:
                point = spearman(y, pred)
                lo, hi = bootstrap_metric_ci(y, pred, spearman, resamples=RESAMPLES)
            intervals.append({
                "split": kind, "model": name, "spearman": point,
                "ci_low": lo, "ci_high": hi, "n": int(len(y)),
            })
            if math.isnan(point):
                print(f"{kind:<16} {name:<18} Spearman n/a (constant predictor)")
            else:
                print(f"{kind:<16} {name:<18} Spearman {point:.3f} "
                      f"[{lo:.3f}, {hi:.3f}]")

        for a, b in COMPARISONS:
            result = robust_difference(
                y, predictions[a], predictions[b], spearman, resamples=RESAMPLES
            )
            comparisons.append({"split": kind, "a": a, "b": b, **result})
            if math.isnan(result["difference_mean"]):
                print(f"{kind:<16} {a} - {b}: n/a (constant predictor)")
                continue
            if result["seed_dependent"]:
                verdict = (f"SEED-DEPENDENT ({result['seed_agreement']:.0%} of "
                           f"{result['seeds_tried']} seeds) - unresolved")
            elif result["resolved"]:
                verdict = "resolved"
            else:
                verdict = "unresolved"
            print(f"{kind:<16} {a} - {b}: {result['difference_mean']:+.3f} "
                  f"[{result['ci_low']:+.3f}, {result['ci_high']:+.3f}]  {verdict}")
        print()

    payload = {
        "method": (
            "Paired bootstrap on saved test predictions; MLP resamples also "
            "draw one of five model seeds, so intervals cover sampling and "
            "seed noise. Every verdict is required to hold across nine "
            "bootstrap RNG seeds; the reported interval is the widest seen."
        ),
        "resamples": RESAMPLES,
        "multiplicity": {
            "comparisons": len(comparisons),
            "level": 0.95,
            "expected_false_positives_if_all_null": round(
                0.05 * len([c for c in comparisons
                            if c["seeds_tried"] and c["resolved"] is not None]), 2
            ),
            # None records a DECISION, not an unfinished field: the owner
            # chose on 2026-12-22 to report these as exploratory and apply no
            # correction. Correcting eighteen comparisons would imply they were
            # a pre-registered family, and they were not - they were chosen
            # after seeing the results. An uncorrected family reported WITHOUT
            # saying so is the actual error; saying so costs nothing.
            "correction_applied": None,
            "reporting": "exploratory",
            "decided": "2026-12-22, by the project owner",
            "note": (
                "No multiplicity correction is applied. At 95% across this "
                "many comparisons, roughly one apparent effect is expected by "
                "chance alone. Whether M4 applies a correction or frames these "
                "as exploratory is a presentation decision for the owner, not "
                "one to make silently here."
            ),
            "not_addressed_by_seed_agreement": (
                "The nine-seed agreement rule does NOT reduce this. All nine "
                "seeds resample the SAME test set, so agreement measures "
                "whether the computation reproduces, not whether the effect is "
                "real: a comparison can agree 9 of 9 and still be a false "
                "positive from one lucky draw of the test set, because every "
                "seed inherits that draw. On this dataset the two happened to "
                "flag the same row; that is a coincidence, not a property."
            ),
        },
        "intervals": intervals,
        "comparisons": comparisons,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_table(intervals, comparisons)
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")
    return 0


def _pooled_ci(y, variants, metric, resamples):
    """Interval for a non-deterministic model: resample pairs AND seeds."""
    import numpy as np

    rng = np.random.default_rng(20251222)
    n = len(y)
    stats = []
    for _ in range(resamples):
        idx = rng.integers(0, n, size=n)
        pred = variants[rng.integers(0, len(variants))]
        value = metric(y[idx], pred[idx])
        if np.isfinite(value):
            stats.append(value)
    if not stats:
        return float("nan"), float("nan")
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def _write_table(intervals: list[dict], comparisons: list[dict]) -> None:
    lines = [
        "# Are the ranking differences real?",
        "",
        "Generated by `scripts/compare_rankings.py`. Do not edit by hand.",
        "",
        "Spearman with a 95% bootstrap interval. The MLP's interval pools its",
        "five seeds, so it covers seed noise as well as sampling noise.",
        "",
        "| Split | Model | Spearman | 95% CI |",
        "| --- | --- | ---: | :---: |",
    ]
    for row in intervals:
        if math.isnan(row["spearman"]):
            lines.append(
                f"| {row['split']} | {row['model']} | n/a | constant predictor |"
            )
            continue
        lines.append(
            f"| {row['split']} | {row['model']} | {row['spearman']:.3f} | "
            f"{row['ci_low']:.3f}–{row['ci_high']:.3f} |"
        )
    resolved = sum(1 for r in comparisons if r.get("resolved"))
    lines += [
        "",
        "## Paired differences",
        "",
        f"**{resolved} of {len(comparisons)} comparisons are resolved.** A",
        "verdict counts as resolved only if all nine bootstrap RNG seeds agree.",
        "",
        "**That rule is about reproducibility, not about being right.** All nine",
        "seeds resample the same test set, so agreement says the computation is",
        "stable — not that the effect is real. A comparison can agree 9 of 9 and",
        "still be a false positive from one lucky draw of the test set, because",
        "every seed inherits that same draw.",
        "",
        "**These comparisons are reported as exploratory.** No multiplicity",
        "correction is applied, and none is intended: at 95% across eighteen",
        "intervals, roughly one apparent effect is expected by chance alone.",
        "That is a separate problem from seed stability and is **not** fixed by",
        "the rule above. No individual comparison here should be called",
        "significant.",
        "",
        "Why not correct: a correction would imply these were a pre-registered",
        "family of tests. They were not — they were chosen after seeing the",
        "results. Reporting an uncorrected family *without saying so* is the",
        "error; saying so costs nothing. This is a benchmark study of how much",
        "harder each split is, not a contest between models.",
        "",
        "The study's conclusions do not rest on this table. The split ordering",
        "and the RMSE-versus-floor results are measured separately and would",
        "stand if this table were removed entirely.",
        "",
        "Each resample scores both models on the same drawn pairs. An interval",
        "containing zero means **unresolved at this test size** — not that the",
        "models are equal.",
        "",
        "| Split | Comparison | Difference | 95% CI (widest of 9 seeds) | Verdict |",
        "| --- | --- | ---: | :---: | --- |",
    ]
    for row in comparisons:
        if math.isnan(row["difference_mean"]):
            lines.append(
                f"| {row['split']} | {row['a']} − {row['b']} | n/a | n/a | "
                "constant predictor |"
            )
            continue
        if row["seed_dependent"]:
            verdict = (f"**seed-dependent** ({row['seed_agreement']:.0%}) "
                       "— unresolved")
        elif row["resolved"]:
            verdict = "resolved"
        else:
            verdict = "**unresolved**"
        lines.append(
            f"| {row['split']} | {row['a']} − {row['b']} | "
            f"{row['difference_mean']:+.3f} | "
            f"{row['ci_low']:+.3f}–{row['ci_high']:+.3f} | {verdict} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
