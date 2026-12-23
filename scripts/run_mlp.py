"""Train the M3 MLP on all six splits, five seeds each, and save the results.

Run:  python scripts/embed_proteins.py   (once)
      python scripts/run_mlp.py

Discipline, same as M2 and enforced here rather than trusted:

  * Hyperparameters chosen on the `random` split's VALIDATION set only, with a
    single seed, then frozen and used unchanged everywhere. See docs/splits.md.
  * Early stopping also watches validation only.
  * Each split's test set is scored once per seed, after freezing.
  * FIVE seeds per split, as the brief requires, reported as mean and standard
    deviation. One run is a sample, not a result.

Compute budget: the brief caps a step at about 30 minutes on CPU. A fit takes
roughly half a minute at batch 512, so the grid is deliberately small (4 points)
and the seeds are the priority - knowing the spread matters more than squeezing
the last 0.01 of validation RMSE out of a tuning scan.

Outputs:
  docs/assets/m3_mlp_results.json   every run, machine-readable
  docs/assets/m3_results.md         MLP table, mean +/- sd over seeds
  docs/assets/m2_m3_comparison.png  the main chart: all four models, six splits
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CLEAN_PATH = REPO_ROOT / "data" / "bindingdb_kd_clean.tsv"
EMBEDDINGS = REPO_ROOT / "data" / "protein_embeddings.npz"
ASSETS = REPO_ROOT / "docs" / "assets"
M2_RESULTS = ASSETS / "m2_baseline_results.json"
RESULTS_JSON = ASSETS / "m3_mlp_results.json"
RESULTS_MD = ASSETS / "m3_results.md"
CHART = ASSETS / "m2_m3_comparison.png"
#: One row per seed, per split, so Spearman can be bootstrapped without refitting.
PREDICTIONS = ASSETS / "m3_predictions.npz"

SEED = 20251222
SEEDS = (0, 1, 2, 3, 4)
TUNING_SPLIT = "random"
TORCH_THREADS = 10
DRUG_DIM = 2048

SPLIT_ORDER = (
    "random",
    "new_drug",
    "new_protein",
    "scaffold",
    "protein_cluster",
    "both_new",
)

#: Deliberately small; see the module docstring on the compute budget.
GRID = (
    {"hidden": (256, 64), "learning_rate": 1e-3},
    {"hidden": (256, 64), "learning_rate": 2e-3},
    {"hidden": (512, 128), "learning_rate": 1e-3},
    {"hidden": (512, 128), "learning_rate": 2e-3},
)
FIXED = {"dropout": 0.1, "batch_size": 512, "max_epochs": 60, "patience": 6}


def main() -> int:
    import numpy as np
    import pandas as pd
    import torch

    from dpb.features import fingerprint_matrix, load_embeddings
    from dpb.metrics import evaluate
    from dpb.mlp import MLPRegressor
    from dpb.protein_clusters import cluster_proteins
    from dpb.scaffolds import scaffold_groups
    from dpb.splits import build_all_splits

    for path, hint in ((CLEAN_PATH, "prepare_data.py"), (EMBEDDINGS, "embed_proteins.py")):
        if not path.exists():
            print(f"{path} not found. Run scripts/{hint} first.", file=sys.stderr)
            return 1

    torch.set_num_threads(TORCH_THREADS)
    started = time.perf_counter()

    df = pd.read_csv(CLEAN_PATH, sep="\t", encoding="utf-8")
    embeddings = load_embeddings(EMBEDDINGS)
    smiles = sorted(df["Drug"].unique())
    fingerprints = fingerprint_matrix(smiles)
    smiles_row = {s: i for i, s in enumerate(smiles)}
    print(f"pairs {len(df):,} · fingerprints {fingerprints.shape} · "
          f"embeddings {len(embeddings):,}")

    id_to_smiles = df.drop_duplicates("Drug_ID").set_index("Drug_ID")["Drug"].to_dict()
    key_to_seq = (
        df.drop_duplicates("Protein_Key").set_index("Protein_Key")["Target"].to_dict()
    )
    clustering = cluster_proteins(key_to_seq)
    splits = build_all_splits(
        df, SEED, scaffold_groups(id_to_smiles), clustering.assignment
    )

    def features(frame: pd.DataFrame) -> np.ndarray:
        drug = fingerprints[[smiles_row[s] for s in frame["Drug"]]]
        protein = np.stack([embeddings[k] for k in frame["Protein_Key"]])
        return np.hstack([drug, protein])

    # --- tuning: one split, one seed, validation only ------------------------
    tune = splits[TUNING_SPLIT]
    x_train, x_valid = features(tune.train), features(tune.valid)
    y_train = tune.train["pKd"].to_numpy()
    y_valid = tune.valid["pKd"].to_numpy()
    print(f"\ntuning on {TUNING_SPLIT} validation ({len(x_valid):,} pairs), "
          f"input dim {x_train.shape[1]}")

    scan = []
    for config in GRID:
        t0 = time.perf_counter()
        model = MLPRegressor(**config, **FIXED, seed=0)
        model.fit(x_train, y_train, x_valid, y_valid, DRUG_DIM)
        scan.append({
            "hidden": list(config["hidden"]),
            "learning_rate": config["learning_rate"],
            "valid_rmse": model.result_.best_valid_rmse,
            "best_epoch": model.result_.best_epoch,
            "seconds": time.perf_counter() - t0,
        })
        print(f"  hidden={str(config['hidden']):<12} lr={config['learning_rate']:<7} "
              f"valid RMSE {model.result_.best_valid_rmse:.4f} "
              f"(best epoch {model.result_.best_epoch}, "
              f"{scan[-1]['seconds']:.0f} s)")
    best = min(scan, key=lambda r: r["valid_rmse"])
    chosen = {"hidden": tuple(best["hidden"]), "learning_rate": best["learning_rate"]}
    print(f"\nchosen: hidden={chosen['hidden']} lr={chosen['learning_rate']} — "
          f"frozen for every split and seed\n")
    del x_train, x_valid

    # --- evaluation: five seeds per split, test touched once per seed --------
    runs = []
    saved: dict[str, np.ndarray] = {}
    for kind in SPLIT_ORDER:
        split = splits[kind]
        xt, xv, xs = features(split.train), features(split.valid), features(split.test)
        yt = split.train["pKd"].to_numpy()
        yv = split.valid["pKd"].to_numpy()
        ys = split.test["pKd"].to_numpy()
        for seed in SEEDS:
            t0 = time.perf_counter()
            model = MLPRegressor(**chosen, **FIXED, seed=seed)
            model.fit(xt, yt, xv, yv, DRUG_DIM)
            pred = model.predict(xs)
            saved[f"{kind}|mlp|seed{seed}"] = pred.astype("float32")
            # Validation predictions from the SAME fitted model, so M5 can
            # tune a blend on validation and apply it to these test
            # predictions without the two coming from different fits.
            saved[f"{kind}|valid|mlp|seed{seed}"] = (
                model.predict(xv).astype("float32")
            )
            saved[f"{kind}|valid|y_true"] = yv.astype("float32")
            saved[f"{kind}|y_true"] = ys.astype("float32")
            scores = evaluate(ys, pred)
            runs.append({
                "split": kind,
                "model": "mlp",
                "seed": seed,
                **scores,
                "best_epoch": model.result_.best_epoch,
                "epochs_run": model.result_.epochs_run,
                "valid_rmse": model.result_.best_valid_rmse,
                "seconds": time.perf_counter() - t0,
            })
            print(f"{kind:<16} seed {seed}  test RMSE {scores['rmse']:.3f}  "
                  f"Spearman {scores['spearman']:.3f}  "
                  f"({runs[-1]['seconds']:.0f} s, {model.result_.epochs_run} epochs)")
        del xt, xv, xs

    summary = _summarise(runs)
    elapsed = time.perf_counter() - started
    payload = {
        "seed_for_splits": SEED,
        "model_seeds": list(SEEDS),
        "tuning_split": TUNING_SPLIT,
        "chosen_hyperparameters": {**{k: list(v) if isinstance(v, tuple) else v
                                      for k, v in chosen.items()}, **FIXED},
        "validation_scan": scan,
        "clustering_method": clustering.method,
        "runs": runs,
        "summary": summary,
        "runtime_seconds": elapsed,
    }
    ASSETS.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(PREDICTIONS, **saved)
    _write_table(summary, payload)
    _write_chart(summary)

    print(f"\nran in {elapsed / 60:.1f} min")
    for path in (RESULTS_JSON, RESULTS_MD, CHART, PREDICTIONS):
        print(f"wrote {path}")
    return 0


def _summarise(runs: list[dict]) -> list[dict]:
    import numpy as np

    out = []
    for kind in SPLIT_ORDER:
        rows = [r for r in runs if r["split"] == kind]
        entry = {"split": kind, "n": rows[0]["n"], "seeds": len(rows)}
        for metric in ("rmse", "spearman", "pearson"):
            values = np.array([r[metric] for r in rows], dtype=float)
            entry[f"{metric}_mean"] = float(values.mean())
            entry[f"{metric}_sd"] = float(values.std(ddof=1))
        entry["best_epoch_mean"] = float(
            np.mean([r["best_epoch"] for r in rows])
        )
        out.append(entry)
    return out


def _load_m2() -> dict:
    if not M2_RESULTS.exists():
        return {}
    data = json.loads(M2_RESULTS.read_text(encoding="utf-8"))
    return {(r["split"], r["model"]): r for r in data["results"]}


def _write_table(summary: list[dict], payload: dict) -> None:
    m2 = _load_m2()
    lines = [
        "# M3 results — ESM-2 + Morgan MLP",
        "",
        "Generated by `scripts/run_mlp.py`. Do not edit by hand.",
        "",
        f"Five seeds {payload['model_seeds']} per split, reported as mean ± sd. "
        f"Hyperparameters `{json.dumps(payload['chosen_hyperparameters'])}`, "
        f"chosen on the `{payload['tuning_split']}` split's validation set and "
        "applied unchanged everywhere.",
        "",
        "`RMSE / floor` divides by the same split's M2 `global_mean` RMSE, so the",
        "splits are comparable; below 1.000 beats predicting the training mean.",
        "",
        "| Split | n | RMSE (mean ± sd) | RMSE / floor | Spearman | Best NN/baseline RMSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        floor = m2.get((row["split"], "global_mean"), {}).get("rmse")
        nn = m2.get((row["split"], "nearest_neighbour"), {}).get("rmse")
        entity = m2.get((row["split"], "entity_mean"), {}).get("rmse")
        best_m2 = min(v for v in (nn, entity) if v is not None) if nn else None
        rel = f"{row['rmse_mean'] / floor:.3f}" if floor else "n/a"
        lines.append(
            f"| {row['split']} | {row['n']:,} | "
            f"{row['rmse_mean']:.3f} ± {row['rmse_sd']:.3f} | {rel} | "
            f"{row['spearman_mean']:.3f} ± {row['spearman_sd']:.3f} | "
            f"{best_m2:.3f} |" if best_m2 else
            f"| {row['split']} | {row['n']:,} | "
            f"{row['rmse_mean']:.3f} ± {row['rmse_sd']:.3f} | {rel} | "
            f"{row['spearman_mean']:.3f} ± {row['spearman_sd']:.3f} | n/a |"
        )
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_chart(summary: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    m2 = _load_m2()
    series = [
        ("global_mean", "#9aa5b1"),
        ("entity_mean", "#3b6ea5"),
        ("nearest_neighbour", "#c2492f"),
        ("mlp", "#4a7c59"),
    ]
    x = np.arange(len(SPLIT_ORDER))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    for offset, (name, colour) in zip((-1.5, -0.5, 0.5, 1.5), series):
        values, errors = [], []
        for kind in SPLIT_ORDER:
            if name == "mlp":
                row = next(r for r in summary if r["split"] == kind)
                values.append(row["rmse_mean"])
                errors.append(row["rmse_sd"])
            else:
                row = m2.get((kind, name))
                values.append(row["rmse"] if row else np.nan)
                errors.append(0.0)
        ax.bar(
            x + offset * width, values, width, label=name.replace("_", " "),
            color=colour, yerr=errors, capsize=2,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("_", "\n") for k in SPLIT_ORDER])
    ax.set_ylabel("test RMSE (pKd)   lower is better")
    ax.set_title(
        "Baselines and the ESM-2 MLP across split types, easiest to hardest\n"
        "MLP bars are the mean of five seeds; whiskers are one standard deviation"
    )
    ax.legend(frameon=False, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHART)


if __name__ == "__main__":
    raise SystemExit(main())
