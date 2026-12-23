"""Run the three M2 baselines across all six splits and save the results.

Run:  python scripts/run_baselines.py

Discipline, which is the whole point of M1 and is enforced here rather than
trusted:

  * Hyperparameters are chosen on VALIDATION data only.
  * They are tuned ONCE, on the `random` split, and carried to every other
    split unchanged. docs/splits.md gives the reasoning: the hardest split's
    validation set is far too small to choose on, and holding the setting fixed
    keeps a difference between splits a difference in DIFFICULTY rather than in
    how hard each was tuned.
  * The test set of each split is touched once, at the end, after the settings
    are frozen.

Outputs, all committed so the report can read them:
  docs/assets/m2_baseline_results.json   every metric, machine-readable
  docs/assets/m2_results.md              the results table
  docs/assets/m2_baselines.png           the main chart
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CLEAN_PATH = REPO_ROOT / "data" / "bindingdb_kd_clean.tsv"
ASSETS = REPO_ROOT / "docs" / "assets"
RESULTS_JSON = ASSETS / "m2_baseline_results.json"
RESULTS_MD = ASSETS / "m2_results.md"
CHART = ASSETS / "m2_baselines.png"
#: Test predictions, so any metric can be bootstrapped later without refitting.
PREDICTIONS = ASSETS / "m2_predictions.npz"

SEED = 20251222
TUNING_SPLIT = "random"

#: Easiest to hardest. The order the chart and table use.
SPLIT_ORDER = (
    "random",
    "new_drug",
    "new_protein",
    "scaffold",
    "protein_cluster",
    "both_new",
)

ENTITY_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
NN_TOP_K = (5, 15, 30)
NN_POWER = (1.0, 2.0, 3.0)


def main() -> int:
    import numpy as np
    import pandas as pd

    from dpb.baselines import EntityMean, GlobalMean, NearestNeighbour
    from dpb.metrics import bootstrap_rmse_ci, evaluate
    from dpb.protein_clusters import cluster_proteins
    from dpb.scaffolds import scaffold_groups
    from dpb.splits import build_all_splits

    if not CLEAN_PATH.exists():
        print(f"{CLEAN_PATH} not found. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    started = time.perf_counter()
    df = pd.read_csv(CLEAN_PATH, sep="\t", encoding="utf-8")
    print(f"pairs: {len(df):,}")

    id_to_smiles = df.drop_duplicates("Drug_ID").set_index("Drug_ID")["Drug"].to_dict()
    key_to_seq = (
        df.drop_duplicates("Protein_Key").set_index("Protein_Key")["Target"].to_dict()
    )
    scaffold_of = scaffold_groups(id_to_smiles)
    clustering = cluster_proteins(key_to_seq)
    print(f"scaffolds: {len(set(scaffold_of.values())):,}")
    print(f"protein clusters: {len(set(clustering.assignment.values())):,} "
          f"via {clustering.method}")

    splits = build_all_splits(df, SEED, scaffold_of, clustering.assignment)
    for kind in SPLIT_ORDER:
        s = splits[kind]
        print(f"  {kind:<16} {s.sizes['train']:>6,} / {s.sizes['valid']:>5,} / "
              f"{s.sizes['test']:>5,}  (dropped {s.sizes['dropped']:,})")

    # --- tuning, on the easiest split's validation set only -----------------
    tune = splits[TUNING_SPLIT]
    print(f"\ntuning on {TUNING_SPLIT} validation ({len(tune.valid):,} pairs)")

    entity_scores = {}
    for w in ENTITY_WEIGHTS:
        pred = EntityMean(drug_weight=w).fit_predict(tune.train, tune.valid)
        entity_scores[w] = evaluate(tune.valid["pKd"].to_numpy(), pred)["rmse"]
        print(f"  entity_mean drug_weight={w:<5} valid RMSE {entity_scores[w]:.4f}")
    best_weight = min(entity_scores, key=entity_scores.get)

    nn = NearestNeighbour().fit(tune.train)
    nn_scores = {}
    for k in NN_TOP_K:
        for power in NN_POWER:
            nn.top_k, nn.power = k, power
            pred = nn.predict(tune.valid)
            nn_scores[(k, power)] = evaluate(
                tune.valid["pKd"].to_numpy(), pred
            )["rmse"]
            print(f"  nearest_neighbour top_k={k:<3} power={power:<4} "
                  f"valid RMSE {nn_scores[(k, power)]:.4f}")
    best_k, best_power = min(nn_scores, key=nn_scores.get)

    chosen = {
        "entity_mean": {"drug_weight": best_weight},
        "nearest_neighbour": {"top_k": best_k, "power": best_power},
    }
    print(f"\nchosen on validation: {json.dumps(chosen)}")
    print("these are now frozen and used unchanged on every split\n")

    # --- evaluation, test sets, once ----------------------------------------
    rows = []
    saved: dict[str, np.ndarray] = {}
    for kind in SPLIT_ORDER:
        split = splits[kind]
        y = split.test["pKd"].to_numpy()
        models = [
            GlobalMean(),
            EntityMean(drug_weight=best_weight),
            NearestNeighbour(top_k=best_k, power=best_power),
        ]
        for model in models:
            pred = model.fit_predict(split.train, split.test)
            saved[f"{kind}|{model.name}"] = pred.astype("float32")
            saved[f"{kind}|y_true"] = y.astype("float32")
            # M5 tunes a blend between models and must tune it on VALIDATION
            # only, so the fitted model predicts the validation set too. The
            # same fitted model produces both, which matters: a blend tuned
            # against one fit and applied to another is not the blend that was
            # chosen. Predicting is cheap; refitting is what costs.
            valid_pred = model.predict(split.valid)
            saved[f"{kind}|valid|{model.name}"] = valid_pred.astype("float32")
            saved[f"{kind}|valid|y_true"] = (
                split.valid["pKd"].to_numpy().astype("float32")
            )
            if isinstance(model, NearestNeighbour):
                # The gate: similarity to the single closest training pair.
                saved[f"{kind}|valid|best_similarity"] = (
                    model.best_similarity_.astype("float32")
                )
                model.predict(split.test)  # refill best_similarity_ for test
                saved[f"{kind}|best_similarity"] = (
                    model.best_similarity_.astype("float32")
                )
            scores = evaluate(y, pred)
            lo, hi = bootstrap_rmse_ci(y, pred)
            row = {
                "split": kind,
                "model": model.name,
                **scores,
                "rmse_ci_low": lo,
                "rmse_ci_high": hi,
                "train_pairs": int(len(split.train)),
            }
            if isinstance(model, NearestNeighbour):
                row["fallback_fraction"] = model.fallbacks_ / len(split.test)
            if isinstance(model, EntityMean):
                row["coverage"] = model.coverage_
            rows.append(row)
            print(f"{kind:<16} {model.name:<18} RMSE {scores['rmse']:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]  Spearman "
                  f"{scores['spearman']:.3f}" if not np.isnan(scores["spearman"])
                  else f"{kind:<16} {model.name:<18} RMSE {scores['rmse']:.3f} "
                       f"[{lo:.3f}, {hi:.3f}]  Spearman n/a (constant)")

    # RMSE is not comparable across splits on its own: each split's test set has
    # a different label spread, so part of any difference is the spread, not the
    # difficulty. Dividing by the same split's global-mean RMSE removes that and
    # answers the question the project actually asks - how much of the baseline
    # error does a model remove, and does that shrink as the split gets harder?
    floors = {
        r["split"]: r["rmse"] for r in rows if r["model"] == "global_mean"
    }
    for row in rows:
        row["rmse_vs_global_mean"] = row["rmse"] / floors[row["split"]]

    elapsed = time.perf_counter() - started
    payload = {
        "seed": SEED,
        "pairs": int(len(df)),
        "tuning_split": TUNING_SPLIT,
        "tuning_note": (
            "Hyperparameters chosen on the random split's validation set and "
            "applied unchanged to every split; see docs/splits.md."
        ),
        "chosen_hyperparameters": chosen,
        "validation_scan": {
            "entity_mean_drug_weight": {str(k): v for k, v in entity_scores.items()},
            "nearest_neighbour_top_k_power": {
                f"{k}_{p}": v for (k, p), v in nn_scores.items()
            },
        },
        "clustering_method": clustering.method,
        "clustering_details": clustering.details,
        "split_sizes": {k: splits[k].sizes for k in SPLIT_ORDER},
        "results": rows,
        "runtime_seconds": elapsed,
    }
    ASSETS.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    np.savez_compressed(PREDICTIONS, **saved)
    _write_table(rows, payload)
    _write_chart(rows)
    print(f"\nran in {elapsed:.0f} s")
    for path in (RESULTS_JSON, RESULTS_MD, CHART, PREDICTIONS):
        print(f"wrote {path}")
    return 0


def _write_table(rows: list[dict], payload: dict) -> None:
    """The results table, generated - never typed by hand. See CLAUDE.md."""
    import math

    lines = [
        "# M2 baseline results",
        "",
        "Generated by `scripts/run_baselines.py`. Do not edit by hand.",
        "",
        f"Seed {payload['seed']} · {payload['pairs']:,} pairs · "
        f"protein clusters via {payload['clustering_method']}.",
        "",
        "Hyperparameters were chosen on the "
        f"`{payload['tuning_split']}` split's validation set and applied "
        "unchanged everywhere: "
        f"`{json.dumps(payload['chosen_hyperparameters'])}`.",
        "",
        "RMSE is in pKd units, lower is better; the bracket is a 95% bootstrap",
        "interval. Spearman is n/a for a constant predictor.",
        "",
        "`RMSE / floor` divides by the same split's global-mean RMSE, because",
        "each split's test set has a different label spread and raw RMSE is",
        "therefore not comparable across splits. Below 1.000 means the model",
        "beats predicting the training mean; 1.000 means it has learned nothing.",
        "",
        "| Split | Model | n | RMSE | 95% CI | RMSE / floor | Spearman | Pearson |",
        "| --- | --- | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        sp = "n/a" if math.isnan(row["spearman"]) else f"{row['spearman']:.3f}"
        pe = "n/a" if math.isnan(row["pearson"]) else f"{row['pearson']:.3f}"
        lines.append(
            f"| {row['split']} | {row['model']} | {row['n']:,} | "
            f"{row['rmse']:.3f} | {row['rmse_ci_low']:.3f}–{row['rmse_ci_high']:.3f} | "
            f"{row['rmse_vs_global_mean']:.3f} | {sp} | {pe} |"
        )
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_chart(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    models = ["global_mean", "entity_mean", "nearest_neighbour"]
    colours = {"global_mean": "#9aa5b1", "entity_mean": "#3b6ea5",
               "nearest_neighbour": "#c2492f"}
    x = np.arange(len(SPLIT_ORDER))
    width = 0.26

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    for offset, model in zip((-width, 0.0, width), models):
        vals, errs = [], [[], []]
        for kind in SPLIT_ORDER:
            row = next(r for r in rows if r["split"] == kind and r["model"] == model)
            vals.append(row["rmse"])
            errs[0].append(row["rmse"] - row["rmse_ci_low"])
            errs[1].append(row["rmse_ci_high"] - row["rmse"])
        ax.bar(
            x + offset, vals, width, label=model.replace("_", " "),
            color=colours[model], yerr=errs, capsize=2,
            error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
        )
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("_", "\n") for k in SPLIT_ORDER])
    ax.set_ylabel("test RMSE (pKd)   lower is better")
    ax.set_title("M2 baselines across split types, easiest to hardest")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHART)


if __name__ == "__main__":
    raise SystemExit(main())
