"""M6: the ten worst-predicted test pairs per split, and what they have in common.

Run:  python scripts/analyse_errors.py

Scores the project's best model - the frozen-weight blend from M5, averaged
over its five MLP seeds - and lists where it fails hardest on each split.

Two rules this script holds to, because error analysis is where a benchmark
study most easily starts inventing biology:

  * **Every pattern is measured against a base rate.** "Six of the ten worst
    pairs are weak binders" means nothing until you know what share of the
    test set is weak binders. Each pattern below reports both, and the
    enrichment between them.
  * **Every interpretation is labelled a hypothesis** and none is tested
    here. The brief asks for patterns and interpretations offered for
    comment, not conclusions.

The predictions are averaged over seeds before ranking the errors. A single
seed's worst ten would partly be that seed's noise; the average is the model
the project actually reports.

Writes docs/assets/m6_error_analysis.json, m6_error_analysis.md and
m6_error_patterns.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CLEAN_PATH = REPO_ROOT / "data" / "bindingdb_kd_clean.tsv"
ASSETS = REPO_ROOT / "docs" / "assets"
M2_PRED = ASSETS / "m2_predictions.npz"
M5_PRED = ASSETS / "m5_predictions.npz"
OUT_JSON = ASSETS / "m6_error_analysis.json"
OUT_MD = ASSETS / "m6_error_analysis.md"
OUT_CHART = ASSETS / "m6_error_patterns.png"

SEED = 20251222
WORST_N = 10
SPLIT_ORDER = (
    "random",
    "new_drug",
    "scaffold",
    "new_protein",
    "protein_cluster",
    "both_new",
)
#: Decision 9 kept these; they are a round-decade pile-up at 100 uM and a
#: prime suspect for unpredictable labels.
SENTINEL_PKD = 4.0
HIGH_PKD = 12.0


def main() -> int:
    import numpy as np
    import pandas as pd

    for path, hint in ((CLEAN_PATH, "prepare_data.py"),
                       (M2_PRED, "run_baselines.py"),
                       (M5_PRED, "run_combined.py")):
        if not path.exists():
            print(f"{path} not found. Run scripts/{hint} first.", file=sys.stderr)
            return 1

    from dpb.protein_clusters import cluster_proteins
    from dpb.scaffolds import scaffold_groups
    from dpb.splits import build_all_splits

    df = pd.read_csv(CLEAN_PATH, sep="\t", encoding="utf-8")
    id_to_smiles = df.drop_duplicates("Drug_ID").set_index("Drug_ID")["Drug"].to_dict()
    key_to_seq = (
        df.drop_duplicates("Protein_Key").set_index("Protein_Key")["Target"].to_dict()
    )
    clustering = cluster_proteins(key_to_seq)
    splits = build_all_splits(
        df, SEED, scaffold_groups(id_to_smiles), clustering.assignment
    )

    m2, m5 = np.load(M2_PRED), np.load(M5_PRED)
    worst_rows, patterns = [], []

    for kind in SPLIT_ORDER:
        test = splits[kind].test.reset_index(drop=True)
        train = splits[kind].train
        y = m2[f"{kind}|y_true"].astype(float)
        if len(y) != len(test):
            print(f"{kind}: saved predictions ({len(y)}) do not match the "
                  f"rebuilt split ({len(test)}). The split seed or the cleaned "
                  "data has changed since the predictions were saved.",
                  file=sys.stderr)
            return 2
        assert np.allclose(y, test["pKd"].to_numpy(), atol=1e-4), (
            f"{kind}: rebuilt split's labels differ from the saved ones"
        )

        seeds = sorted(int(k.rsplit("seed", 1)[1]) for k in m5.files
                       if k.startswith(f"{kind}|blend_frozen|seed"))
        prediction = np.mean(
            [m5[f"{kind}|blend_frozen|seed{s}"].astype(float) for s in seeds],
            axis=0,
        )
        similarity = m2[f"{kind}|best_similarity"].astype(float)
        error = prediction - y
        absolute = np.abs(error)

        # how often each test protein and drug appears in TRAINING
        protein_counts = train["Protein_Key"].value_counts()
        drug_counts = train["Drug"].value_counts()
        test_protein_freq = test["Protein_Key"].map(protein_counts).fillna(0).to_numpy()
        test_drug_freq = test["Drug"].map(drug_counts).fillna(0).to_numpy()

        order = np.argsort(-absolute)[:WORST_N]
        for rank, i in enumerate(order, start=1):
            worst_rows.append({
                "split": kind,
                "rank": rank,
                "drug_id": str(test.loc[i, "Drug_ID"]),
                "protein_key": str(test.loc[i, "Protein_Key"])[:12],
                "true_pkd": float(y[i]),
                "predicted_pkd": float(prediction[i]),
                "error": float(error[i]),
                "nearest_pair_similarity": float(similarity[i]),
                "protein_train_pairs": int(test_protein_freq[i]),
                "drug_train_pairs": int(test_drug_freq[i]),
                "measurements_collapsed": int(test.loc[i, "n_measurements"]),
            })

        worst = np.zeros(len(y), dtype=bool)
        worst[order] = True
        patterns.append(_patterns(
            kind, y, prediction, similarity, worst, test_protein_freq,
            test_drug_freq, test["n_measurements"].to_numpy(), np,
        ))
        print(f"{kind:<16} worst {WORST_N}: |error| {absolute[order].min():.2f} "
              f"to {absolute[order].max():.2f} pKd "
              f"(median overall {np.median(absolute):.2f})")

    payload = {
        "model": "blend_frozen, averaged over its five MLP seeds",
        "worst_n": WORST_N,
        "worst_pairs": worst_rows,
        "patterns": patterns,
        "interpretation_status": (
            "Every interpretation in the markdown is a HYPOTHESIS. None is "
            "tested here and none should be reported as a finding."
        ),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(worst_rows, patterns)
    _write_chart(patterns)
    print(f"\nwrote {OUT_JSON}\nwrote {OUT_MD}\nwrote {OUT_CHART}")
    return 0


def _patterns(kind, y, prediction, similarity, worst, protein_freq, drug_freq,
              measurements, np):
    """Each pattern as: share among the worst ten, share overall, enrichment."""
    def share(mask, subset):
        return float(mask[subset].mean()) if subset.sum() else float("nan")

    rest = ~worst
    features = {
        "label at the 100 uM sentinel (pKd 4.0)": np.isclose(y, SENTINEL_PKD),
        "label above pKd 12": y > HIGH_PKD,
        "label in the top decile of the test set": y >= np.quantile(y, 0.9),
        "label in the bottom decile of the test set": y <= np.quantile(y, 0.1),
        "collapsed from a single measurement": measurements == 1,
        "no training pair above 0.3 similarity": similarity < 0.3,
        "protein unseen in training": protein_freq == 0,
        "drug unseen in training": drug_freq == 0,
    }
    rows = []
    for label, mask in features.items():
        in_worst, in_rest = share(mask, worst), share(mask, rest)
        # 0/0 is undefined, not infinite. The first version printed the
        # pattern "label above pKd 12" as an infinite enrichment on splits
        # where NEITHER the worst ten nor the rest contained one, which reads
        # as a dramatic finding about an empty set.
        if in_worst == 0.0 and in_rest == 0.0:
            enrichment = float("nan")
        elif in_rest == 0.0:
            enrichment = float("inf")
        else:
            enrichment = in_worst / in_rest
        rows.append({
            "pattern": label,
            "share_in_worst": in_worst,
            "share_in_rest": in_rest,
            "count_in_rest": int(mask[rest].sum()),
            "enrichment": enrichment,
        })
    return {
        "split": kind,
        "median_absolute_error": float(np.median(np.abs(prediction - y))),
        "worst_absolute_error": float(np.abs(prediction - y)[worst].max()),
        "median_similarity_all": float(np.median(similarity)),
        "max_similarity_all": float(similarity.max()),
        "median_similarity_worst": float(np.median(similarity[worst])),
        "median_similarity_rest": float(np.median(similarity[rest])),
        "mean_signed_error_worst": float((prediction - y)[worst].mean()),
        "over_predicted_in_worst": int(((prediction - y)[worst] > 0).sum()),
        "features": rows,
    }


def _write_markdown(worst_rows, patterns):
    lines = [
        "# M6 error analysis — where the best model fails",
        "",
        "Generated by `scripts/analyse_errors.py`. Do not edit by hand.",
        "",
        "Model: the M5 frozen-weight blend, averaged over its five MLP seeds. "
        "Averaging first matters — one seed's worst ten would partly be that "
        "seed's noise.",
        "",
        "**Every interpretation below is a hypothesis. None is tested.**",
        "",
        "## The ten worst pairs per split",
        "",
        "`similarity` is the pair's similarity to its single most similar "
        "training pair. `protein pairs` and `drug pairs` count how often that "
        "protein and that drug appear in training.",
        "",
    ]
    for kind in SPLIT_ORDER:
        rows = [r for r in worst_rows if r["split"] == kind]
        lines += [
            f"### {kind}",
            "",
            "| # | drug | protein | true pKd | predicted | error | similarity "
            "| protein pairs | drug pairs | measurements |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            lines.append(
                f"| {r['rank']} | `{r['drug_id']}` | `{r['protein_key']}` | "
                f"{r['true_pkd']:.2f} | {r['predicted_pkd']:.2f} | "
                f"{r['error']:+.2f} | {r['nearest_pair_similarity']:.3f} | "
                f"{r['protein_train_pairs']} | {r['drug_train_pairs']} | "
                f"{r['measurements_collapsed']} |"
            )
        lines.append("")

    lines += [
        "## Patterns, measured against their base rates",
        "",
        "A share among the worst ten means nothing on its own. Each pattern "
        "is shown against its share in the rest of the test set, and the "
        "ratio between them. An enrichment near 1.0 means the pattern is no "
        "more common among the failures than anywhere else.",
        "",
    ]
    for entry in patterns:
        lines += [
            f"### {entry['split']}",
            "",
            f"Median |error| across the split: "
            f"{entry['median_absolute_error']:.3f} pKd. Worst: "
            f"{entry['worst_absolute_error']:.3f}. "
            f"{entry['over_predicted_in_worst']} of the worst ten are "
            f"**over**-predictions (mean signed error "
            f"{entry['mean_signed_error_worst']:+.2f}).",
            "",
            f"Median similarity to the nearest training pair: "
            f"{entry['median_similarity_worst']:.3f} among the worst ten "
            f"against {entry['median_similarity_rest']:.3f} elsewhere.",
            "",
            "| pattern | worst ten | rest of split | enrichment |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in entry["features"]:
            value = row["enrichment"]
            if value != value:  # NaN
                enrich = "n/a — absent from both"
            elif value == float("inf"):
                enrich = "∞ — absent from the rest"
            else:
                enrich = f"{value:.1f}×"
            # a share that rounds to 0.0% next to a large enrichment reads as
            # a contradiction, so show the count as well
            rest_share = (f"{row['share_in_rest']:.1%}"
                          if row["share_in_rest"] >= 0.001
                          else f"{row['count_in_rest']} pairs")
            lines.append(
                f"| {row['pattern']} | {row['share_in_worst']:.0%} | "
                f"{rest_share} | {enrich} |"
            )
        lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_chart(patterns):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    x = np.arange(len(SPLIT_ORDER))

    worst = [p["median_similarity_worst"] for p in patterns]
    rest = [p["median_similarity_rest"] for p in patterns]
    left.bar(x - 0.2, rest, 0.4, label="rest of the test set", color="#3b6ea5")
    left.bar(x + 0.2, worst, 0.4, label="the ten worst", color="#c2492f")
    left.set_xticks(x)
    left.set_xticklabels([k.replace("_", "\n") for k in SPLIT_ORDER], fontsize=8)
    left.set_ylabel("median similarity to nearest training pair")
    left.set_title("Are the worst failures the unfamiliar pairs?", fontsize=10)
    left.legend(frameon=False, fontsize=8)
    left.spines[["top", "right"]].set_visible(False)

    extreme = []
    for p in patterns:
        top = next(f for f in p["features"]
                   if f["pattern"] == "label in the top decile of the test set")
        bottom = next(f for f in p["features"]
                      if f["pattern"] == "label in the bottom decile of the test set")
        extreme.append(top["share_in_worst"] + bottom["share_in_worst"])
    right.bar(x, extreme, 0.55, color="#4a7c59")
    right.axhline(0.2, color="#333333", linestyle="--", linewidth=1)
    right.text(-0.45, 0.215, "expected by chance (20%)", fontsize=8, color="#333333")
    right.set_xticks(x)
    right.set_xticklabels([k.replace("_", "\n") for k in SPLIT_ORDER], fontsize=8)
    right.set_ylabel("share of the worst ten in either tail")
    right.set_title("Are the worst failures the extreme labels?", fontsize=10)
    right.set_ylim(0, 1.05)
    right.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_CHART)


if __name__ == "__main__":
    raise SystemExit(main())
