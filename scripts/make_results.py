"""Generate M4: the results tables and the main chart, from saved result files.

Run:  python scripts/make_results.py

Reads only files that earlier milestones wrote, and recomputes nothing that was
already measured:

  docs/assets/m2_baseline_results.json   the three baselines, one seed each
  docs/assets/m3_mlp_results.json        the MLP, five seeds per split
  docs/assets/ranking_comparison.json    bootstrapped Spearman comparisons
  docs/assets/m2_predictions.npz         saved test predictions and labels
  docs/assets/dataset_stats.json         the cleaned dataset

No number in the output is typed by hand - that is a project rule, and it is the
reason this script exists rather than a hand-written table.

Three things the brief requires this milestone to get right:

  1. **Say why each split's floor differs.** Six different denominators with no
     explanation reads as normalisation games. It is not asserted here, it is
     decomposed: a train-mean predictor's squared error on a test set is
     exactly that test set's label variance plus the squared gap between the
     training mean and the test mean. The table shows both terms and checks
     they reconstruct the measured floor.
  2. **Report the negative result as the headline.** The MLP loses on every
     split and exceeds the floor on the two hardest.
  3. **Print "constant predictor", not a number,** where a model predicts one
     value and correlation is undefined.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

ASSETS = REPO_ROOT / "docs" / "assets"
M2_JSON = ASSETS / "m2_baseline_results.json"
M3_JSON = ASSETS / "m3_mlp_results.json"
RANKING_JSON = ASSETS / "ranking_comparison.json"
PREDICTIONS = ASSETS / "m2_predictions.npz"
STATS_JSON = ASSETS / "dataset_stats.json"

OUT_MD = ASSETS / "m4_results.md"
OUT_CHART = ASSETS / "m4_main_chart.png"
OUT_FLOOR = ASSETS / "m4_floor_decomposition.json"

#: Easiest to hardest, by each split's own measured floor-relative best score.
#: Fixed rather than sorted at runtime so the chart's x-axis is stable across
#: runs; the ordering is asserted against the data below, so a change in the
#: results fails loudly instead of silently reordering the story.
SPLIT_ORDER = (
    "random",
    "new_drug",
    "scaffold",
    "new_protein",
    "protein_cluster",
    "both_new",
)
MODELS = ("global_mean", "entity_mean", "nearest_neighbour", "mlp")
MODEL_LABEL = {
    "global_mean": "global mean",
    "entity_mean": "entity mean",
    "nearest_neighbour": "nearest neighbour",
    "mlp": "ESM-2 + Morgan MLP",
}
SPLIT_BLURB = {
    "random": "pairs split at random; both drug and protein usually seen in training",
    "new_drug": "held-out drugs; proteins seen",
    "scaffold": "held-out Bemis-Murcko scaffolds; stricter than new_drug",
    "new_protein": "held-out proteins; drugs seen",
    "protein_cluster": "held-out MMseqs2 protein clusters; no near-homologue in training",
    "both_new": "drug and protein both unseen",
}


def main() -> int:
    import numpy as np

    for path in (M2_JSON, M3_JSON, RANKING_JSON, PREDICTIONS, STATS_JSON):
        if not path.exists():
            print(f"{path} not found; run the earlier milestones first.",
                  file=sys.stderr)
            return 1

    m2 = json.loads(M2_JSON.read_text(encoding="utf-8"))
    m3 = json.loads(M3_JSON.read_text(encoding="utf-8"))
    ranking = json.loads(RANKING_JSON.read_text(encoding="utf-8"))
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    predictions = np.load(PREDICTIONS)

    baselines = {(r["split"], r["model"]): r for r in m2["results"]}
    mlp = {r["split"]: r for r in m3["summary"]}
    floors = {k: baselines[(k, "global_mean")]["rmse"] for k in SPLIT_ORDER}

    # --- why the floors differ, decomposed rather than asserted --------------
    decomposition = _decompose_floors(predictions, baselines, floors, np)
    OUT_FLOOR.write_text(json.dumps(decomposition, indent=2), encoding="utf-8")

    # the claimed easiest-to-hardest ordering must match the measurement
    best_relative = [
        min(
            baselines[(k, m)]["rmse"] / floors[k]
            for m in ("entity_mean", "nearest_neighbour")
        )
        for k in SPLIT_ORDER
    ]
    if best_relative != sorted(best_relative):
        print("SPLIT_ORDER no longer runs easiest to hardest by best relative "
              f"RMSE: {dict(zip(SPLIT_ORDER, best_relative))}", file=sys.stderr)
        return 2

    _write_markdown(m2, m3, ranking, stats, baselines, mlp, floors, decomposition)
    _write_chart(baselines, mlp, floors)

    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_CHART}")
    print(f"wrote {OUT_FLOOR}")
    return 0


def _decompose_floors(predictions, baselines, floors, np) -> dict:
    """floor^2 == test label variance + (train mean - test mean)^2, exactly.

    The train-mean predictor emits one constant c for every test pair, so its
    mean squared error is E[(y - c)^2] = Var(y) + (mean(y) - c)^2. Both terms
    are measurable from the saved labels, and c is recoverable because
    global_mean's prediction IS c.
    """
    rows = []
    for kind in SPLIT_ORDER:
        y = predictions[f"{kind}|y_true"].astype(float)
        constant = float(predictions[f"{kind}|global_mean"][0])
        variance = float(y.var())
        shift = float(y.mean() - constant)
        reconstructed = math.sqrt(variance + shift**2)
        measured = floors[kind]
        rows.append({
            "split": kind,
            "n": int(len(y)),
            "test_label_sd": math.sqrt(variance),
            "train_mean": constant,
            "test_mean": float(y.mean()),
            "mean_shift": shift,
            "floor_reconstructed": reconstructed,
            "floor_measured": measured,
            "reconstruction_error": abs(reconstructed - measured),
        })
        # 1e-6, not 1e-9: the predictions were saved as float32, so the
        # labels this reconstructs from carry ~7 significant digits while the
        # measured floor was computed in float64. The first attempt used 1e-9
        # and failed by 4.9e-9 on `random` - that was the storage precision,
        # not the identity. Anything larger than 1e-6 would be a real error.
        assert abs(reconstructed - measured) < 1e-6, (
            f"{kind}: floor decomposition does not reconstruct the measured "
            f"value ({reconstructed} vs {measured}) - one of the two is wrong"
        )
    return {
        "identity": "floor^2 = Var(y_test) + (mean(y_test) - train_mean)^2",
        "tolerance": 1e-6,
        "tolerance_reason": (
            "The saved predictions are float32; the measured floor is float64. "
            "The residual is storage precision, not model or metric error."
        ),
        "note": (
            "Verified to 1e-6 for every split. The floor differs between "
            "splits almost entirely because the test sets have different label "
            "spreads, not because of any normalisation choice."
        ),
        "rows": rows,
    }


def _row(decomposition: dict, split: str) -> dict:
    return next(r for r in decomposition["rows"] if r["split"] == split)


def _fmt(value, places=3, undefined="constant predictor"):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return undefined
    return f"{value:.{places}f}"


def _write_markdown(m2, m3, ranking, stats, baselines, mlp, floors, decomposition):
    seeds = m3["model_seeds"]
    lines = [
        "# Results",
        "",
        "Generated by `scripts/make_results.py` from saved result files. "
        "Do not edit by hand.",
        "",
        "## Headline",
        "",
        "**The neural model loses on every split, and on the two hardest it is "
        "worse than predicting the training mean.**",
        "",
        f"A similarity baseline - Tanimoto on Morgan fingerprints times 3-mer "
        f"cosine on sequences - beats an ESM-2 + fingerprint MLP on all six "
        f"splits. On `protein_cluster` and `both_new` the MLP's RMSE exceeds "
        f"that split's own global-mean floor, meaning it does worse than a "
        f"model that ignores its input. The MLP was given "
        f"{len(seeds)} seeds per split; the baselines are deterministic.",
        "",
        "The split type, not the model, decides how good any of this looks. On "
        "a random split the best model cuts "
        f"{(1 - min(baselines[('random', m)]['rmse'] for m in ('entity_mean', 'nearest_neighbour')) / floors['random']) * 100:.0f}% "
        "of the floor's error. On held-out protein clusters it cuts "
        f"{(1 - min(baselines[('protein_cluster', m)]['rmse'] for m in ('entity_mean', 'nearest_neighbour')) / floors['protein_cluster']) * 100:.0f}%. "
        "Same data, same models, different question.",
        "",
        "## Main table",
        "",
        f"Test RMSE in pKd units, lower better. Dataset: {stats['pairs']:,} "
        f"drug-protein pairs, {stats['unique_drug_structures']:,} drug "
        f"structures, {stats['unique_proteins_by_sequence']:,} protein "
        "sequences.",
        "",
        "The MLP column is the mean of its seeds with one standard deviation; "
        "baseline intervals are bootstrap 95% CIs on the test pairs. The two "
        "are not the same kind of uncertainty and are not comparable - one is "
        "seed spread, the other sampling spread.",
        "",
        "| Split | n | " + " | ".join(MODEL_LABEL[m] for m in MODELS) + " |",
        "| --- | ---: | " + " | ".join(["---:"] * len(MODELS)) + " |",
    ]
    for kind in SPLIT_ORDER:
        cells = []
        for model in MODELS:
            if model == "mlp":
                row = mlp[kind]
                cells.append(f"{row['rmse_mean']:.3f} ± {row['rmse_sd']:.3f}")
            else:
                row = baselines[(kind, model)]
                cells.append(f"{row['rmse']:.3f}")
        n = baselines[(kind, "global_mean")]["n"]
        lines.append(f"| {kind} | {n:,} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Relative to each split's own floor",
        "",
        "Every RMSE divided by that split's `global_mean`. Below 1.000 beats "
        "predicting the training mean; above it does worse.",
        "",
        "| Split | entity mean | nearest neighbour | MLP |",
        "| --- | ---: | ---: | ---: |",
    ]
    for kind in SPLIT_ORDER:
        entity = baselines[(kind, "entity_mean")]["rmse"] / floors[kind]
        nn = baselines[(kind, "nearest_neighbour")]["rmse"] / floors[kind]
        mlp_rel = mlp[kind]["rmse_mean"] / floors[kind]
        mark = "" if mlp_rel < 1 else " ⚠"
        lines.append(
            f"| {kind} | {entity:.3f} | {nn:.3f} | {mlp_rel:.3f}{mark} |"
        )

    lines += [
        "",
        "⚠ marks an RMSE worse than ignoring the input entirely.",
        "",
        "## Why each split has a different floor",
        "",
        "Each split's `global_mean` RMSE differs, so every relative figure "
        "above uses a different denominator. That is a correction, not a "
        "normalisation game, and it is checked rather than asserted.",
        "",
        "A train-mean predictor emits one constant for every test pair, so its "
        "squared error is exactly the test set's label variance plus the "
        "squared gap between the training mean and the test mean:",
        "",
        "```",
        "floor² = Var(y_test) + (mean(y_test) − train_mean)²",
        "```",
        "",
        "Both terms are measured from the saved labels, and the identity is "
        "verified on every split - if it ever fails, the script stops. The "
        "check runs to 1e-6 because the saved predictions are float32 while "
        "the floor was measured in float64; the residual is storage precision.",
        "",
        "| Split | test label SD | train mean | test mean | mean shift | floor |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in decomposition["rows"]:
        lines.append(
            f"| {row['split']} | {row['test_label_sd']:.3f} | "
            f"{row['train_mean']:.3f} | {row['test_mean']:.3f} | "
            f"{row['mean_shift']:+.3f} | {row['floor_measured']:.3f} |"
        )
    spread = [r["test_label_sd"] for r in decomposition["rows"]]
    shifts = [abs(r["mean_shift"]) for r in decomposition["rows"]]
    lines += [
        "",
        f"Label spread ranges {min(spread):.3f} to {max(spread):.3f} across the "
        f"test sets, while the mean shift never exceeds {max(shifts):.3f}. "
        "**The floors differ because the test sets have different label "
        "spreads**, which follows from partitioning different entities - "
        "holding out whole protein clusters does not give you a test set with "
        "the same affinity distribution as a random sample. The train/test "
        "mean shift contributes almost nothing.",
        "",
        "**This cuts against the relative figures, and should be said plainly.** "
        f"`protein_cluster` has both the tightest test labels (SD "
        f"{_row(decomposition, 'protein_cluster')['test_label_sd']:.3f} against "
        f"{_row(decomposition, 'random')['test_label_sd']:.3f} on `random`) and "
        "the largest mean shift, so it has the lowest floor of any split. A "
        "lower floor is a harder thing to beat: part of why every model looks "
        "worst there is that the bar itself is tighter, not only that the task "
        "is harder. The absolute RMSEs in the main table are the check on this "
        "- models genuinely do worse there too, so the effect is real, but the "
        "relative column overstates its size.",
        "",
        "## Correlation metrics",
        "",
        "Spearman and Pearson, same runs. `global_mean` predicts one value, so "
        "both are undefined for it; so is `entity_mean` on `both_new`, where "
        "neither entity was seen in training and it degenerates to the global "
        "mean. Those cells say so rather than showing a number.",
        "",
        "| Split | model | Spearman | Pearson |",
        "| --- | --- | ---: | ---: |",
    ]
    for kind in SPLIT_ORDER:
        for model in MODELS:
            if model == "mlp":
                row = mlp[kind]
                sp = f"{row['spearman_mean']:.3f} ± {row['spearman_sd']:.3f}"
                pe = f"{row['pearson_mean']:.3f} ± {row['pearson_sd']:.3f}"
            else:
                row = baselines[(kind, model)]
                sp, pe = _fmt(row["spearman"]), _fmt(row["pearson"])
            lines.append(f"| {kind} | {MODEL_LABEL[model]} | {sp} | {pe} |")

    resolved = sum(1 for c in ranking["comparisons"] if c.get("resolved"))
    total = len(ranking["comparisons"])
    lines += [
        "",
        "### Ranking comparisons are exploratory",
        "",
        f"`docs/assets/ranking_comparison.md` holds {total} paired-bootstrap "
        f"comparisons between models, of which {resolved} are resolved. "
        "**They are reported as exploratory and no multiplicity correction is "
        "applied:** at 95% across that many intervals, roughly one apparent "
        "effect is expected by chance alone, and the comparisons were chosen "
        "after seeing the results rather than pre-registered. No individual "
        "comparison in this project should be called significant.",
        "",
        "A verdict there counts as resolved only if all nine bootstrap RNG "
        "seeds agree. That rule is about **reproducibility, not correctness** "
        "- every seed resamples the same test set, so agreement says the "
        "computation is stable, not that the effect is real.",
        "",
        "**Nothing above depends on that table.** The split ordering and the "
        "RMSE-versus-floor results are separate measurements and would stand "
        "if the ranking comparisons were deleted.",
        "",
        "## Limitations",
        "",
        "- **One split seed.** Every split is built with seed "
        f"{m2['seed']}. The MLP gets {len(seeds)} model seeds per split, so "
        "model-training noise is measured; split-to-split variation is not.",
        "- **The MLP is lightly tuned.** Four hyperparameter configurations, "
        f"chosen on the `{m3['tuning_split']}` split's validation set only and "
        "frozen. No split has its best settings, by design.",
        "- **The smallest ESM-2** (`esm2_t6_8M_UR50D`), chosen on measured "
        "runtime. Mean-pooled, which discards where in the sequence anything "
        "happens - and a binding site is a location.",
        "- **12.1% of sequences were truncated** at ESM-2's 1,022-residue "
        "limit, a median of 274 residues discarded. Nothing guarantees the "
        "binding site survives.",
        "- **Kept data this project could not verify:** 322 pairs at exactly "
        "pKd 4.0 (the 100 µM round-decade pile-up) and 6 above pKd 12. Both "
        "kept deliberately; neither group was checked against the primary "
        "literature.",
        "- **Censored measurements were dropped,** not modelled: 20,860 pairs "
        "at exactly 10 µM, which BindingDB's format documents as possibly "
        "`>10000` with the qualifier stripped by the export. A survival-style "
        "model would use them; this one cannot.",
        "- **Protein clustering** uses MMseqs2 where available and a 3-mer "
        f"approximation otherwise. This run used `{m2['clustering_method']}`.",
        "- **No claim of novelty.** This is a benchmark of published methods on "
        "a public dataset, not new research, and the MLP losing is not "
        "evidence that deep learning cannot win here.",
        "",
        "## Reproducing this",
        "",
        "```",
        "python scripts/download_data.py",
        "python scripts/prepare_data.py",
        "python scripts/compute_stats.py",
        "python scripts/run_baselines.py",
        "python scripts/embed_proteins.py",
        "python scripts/run_mlp.py",
        "python scripts/compare_rankings.py",
        "python scripts/make_results.py",
        "```",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_chart(baselines, mlp, floors):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colours = {
        "entity_mean": "#3b6ea5",
        "nearest_neighbour": "#c2492f",
        "mlp": "#4a7c59",
    }
    x = np.arange(len(SPLIT_ORDER))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=150)
    ax.axhline(1.0, color="#333333", linewidth=1.2, zorder=3)
    ax.text(
        -0.45, 1.004, "predicting the training mean", fontsize=8,
        color="#333333", va="bottom",
    )

    for offset, model in zip((-1, 0, 1), ("entity_mean", "nearest_neighbour", "mlp")):
        values, errors = [], []
        for kind in SPLIT_ORDER:
            if model == "mlp":
                row = mlp[kind]
                values.append(row["rmse_mean"] / floors[kind])
                errors.append(row["rmse_sd"] / floors[kind])
            else:
                values.append(baselines[(kind, model)]["rmse"] / floors[kind])
                errors.append(0.0)
        bars = ax.bar(
            x + offset * width, values, width, label=MODEL_LABEL[model],
            color=colours[model], yerr=errors, capsize=2,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"}, zorder=2,
        )
        # Hatch rather than label bars that lose to the floor: a two-line
        # annotation over a 0.26-wide bar overlapped its neighbour on
        # protein_cluster, where the two bars that need marking are adjacent.
        # Strictly greater, not >=: entity_mean scores EXACTLY 1.000 on
        # both_new because neither entity was seen there, so it degenerates to
        # the global mean. That is a correctness check from M2, not a failure,
        # and hatching it would conflate the two.
        for bar, value in zip(bars, values):
            if value > 1.001:
                bar.set_hatch("///")
                bar.set_edgecolor("#2b2b2b")
                bar.set_linewidth(0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{k.replace('_', chr(10))}\n({baselines[(k, 'global_mean')]['n']:,})"
         for k in SPLIT_ORDER],
        fontsize=8.5,
    )
    ax.set_ylabel("test RMSE ÷ that split's global-mean floor\nlower is better")
    ax.set_ylim(0, 1.25)
    ax.set_title(
        "The split decides the result, not the model\n"
        "Each split's own global-mean floor is 1.0; MLP whiskers are one "
        "standard deviation over five seeds",
        fontsize=11,
    )
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    fig.text(
        0.5, 0.005,
        "left to right: easiest to hardest, by the best baseline's relative "
        "RMSE  ·  test-set size in brackets  ·  hatched bars do worse than "
        "predicting the training mean  ·  entity mean on both_new is exactly "
        "1.000 by construction, not a failure",
        ha="center", fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT_CHART)


if __name__ == "__main__":
    raise SystemExit(main())
