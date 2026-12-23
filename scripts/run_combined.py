"""M5: tune the combined model on validation, then score it once on test.

Run:  python scripts/run_combined.py

Needs validation AND test predictions from both models, which
`run_baselines.py` and `run_mlp.py` now save. Nothing is refitted here.

Discipline, which is the point of the milestone rather than a formality:

  * Every gate is chosen on VALIDATION predictions only, per split, per seed.
  * The chosen gate is then applied once to that same seed's test
    predictions. The validation and test predictions come from the same
    fitted model, so the gate that was chosen is the gate that is scored.
  * The constant gate is run as a CONTROL. A blend can beat both parents just
    because averaging two imperfect predictors reduces variance - that is
    free and has nothing to do with similarity. If the similarity gates do no
    better than the constant one, the honest finding is "blending helps,
    gating does not", and this script is built to be able to say that.
  * Isotonic recalibration of the MLP is tested the same way: fitted on
    validation, applied to test.

A negative result is an acceptable outcome and is reported as one.

Writes docs/assets/m5_combined_results.json and docs/assets/m5_results.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

ASSETS = REPO_ROOT / "docs" / "assets"
M2_PRED = ASSETS / "m2_predictions.npz"
M3_PRED = ASSETS / "m3_predictions.npz"
M2_JSON = ASSETS / "m2_baseline_results.json"
M3_JSON = ASSETS / "m3_mlp_results.json"
OUT_JSON = ASSETS / "m5_combined_results.json"
OUT_MD = ASSETS / "m5_results.md"

SPLIT_ORDER = (
    "random",
    "new_drug",
    "scaffold",
    "new_protein",
    "protein_cluster",
    "both_new",
)
#: Gate settings searched on validation. Coarse on purpose: the question is
#: whether gating on similarity helps at all, not what its best parameter is.
MIDPOINTS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
STEEPNESSES = (5.0, 10.0, 20.0)
CONSTANTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def main() -> int:
    import numpy as np

    from dpb.combined import IsotonicRecalibration, SimilarityBlend
    from dpb.metrics import evaluate, rmse

    for path, hint in ((M2_PRED, "run_baselines.py"), (M3_PRED, "run_mlp.py")):
        if not path.exists():
            print(f"{path} not found. Run scripts/{hint} first.", file=sys.stderr)
            return 1

    m2, m3 = np.load(M2_PRED), np.load(M3_PRED)
    missing = [k for k in (f"{SPLIT_ORDER[0]}|valid|nearest_neighbour",
                           f"{SPLIT_ORDER[0]}|valid|mlp|seed0",
                           f"{SPLIT_ORDER[0]}|valid|best_similarity")
               if k not in (set(m2.files) | set(m3.files))]
    if missing:
        print("prediction files predate M5; re-run run_baselines.py and "
              f"run_mlp.py to save validation predictions. Missing: {missing}",
              file=sys.stderr)
        return 1

    baselines = {(r["split"], r["model"]): r
                 for r in json.loads(M2_JSON.read_text(encoding="utf-8"))["results"]}
    mlp_summary = {r["split"]: r for r in
                   json.loads(M3_JSON.read_text(encoding="utf-8"))["summary"]}

    # --- fairness control, decided before reading any test number ---------
    # M2 tuned its baselines ONCE, on the random split's validation set, and
    # froze them for every split. The blends above are tuned per split, so
    # they get an advantage the baselines were denied by design. `frozen` is
    # the like-for-like comparison: one constant weight, chosen on the random
    # split's validation only, applied everywhere - exactly M2's discipline.
    frozen_weight = _choose_frozen_weight(m2, m3, np)
    print(f"frozen blend weight, chosen on random validation only: "
          f"{frozen_weight:.2f}\n")

    runs, choices = [], []
    blend_predictions: dict[str, np.ndarray] = {}
    for kind in SPLIT_ORDER:
        y_valid = m2[f"{kind}|valid|y_true"].astype(float)
        y_test = m2[f"{kind}|y_true"].astype(float)
        assert np.allclose(y_valid, m3[f"{kind}|valid|y_true"].astype(float)), (
            f"{kind}: the two runs used different validation sets"
        )
        nn_valid = m2[f"{kind}|valid|nearest_neighbour"].astype(float)
        nn_test = m2[f"{kind}|nearest_neighbour"].astype(float)
        sim_valid = m2[f"{kind}|valid|best_similarity"].astype(float)
        sim_test = m2[f"{kind}|best_similarity"].astype(float)
        seeds = sorted(
            int(k.rsplit("seed", 1)[1])
            for k in m3.files if k.startswith(f"{kind}|valid|mlp|seed")
        )

        for seed in seeds:
            mlp_valid = m3[f"{kind}|valid|mlp|seed{seed}"].astype(float)
            mlp_test = m3[f"{kind}|mlp|seed{seed}"].astype(float)

            # --- choose each gate on validation, independently -------------
            chosen = {}
            for gate in ("constant", "linear", "logistic"):
                grid = (
                    [(c, 0.0) for c in CONSTANTS] if gate == "constant"
                    else [(m, 0.0) for m in MIDPOINTS] if gate == "linear"
                    else [(m, k) for m in MIDPOINTS for k in STEEPNESSES]
                )
                best = min(
                    grid,
                    key=lambda g: rmse(
                        y_valid,
                        SimilarityBlend(gate, g[0], g[1] or 10.0).predict(
                            nn_valid, mlp_valid, sim_valid
                        ),
                    ),
                )
                blend = SimilarityBlend(gate, best[0], best[1] or 10.0)
                chosen[gate] = {
                    "midpoint": best[0],
                    "steepness": best[1] or 10.0,
                    "valid_rmse": rmse(
                        y_valid, blend.predict(nn_valid, mlp_valid, sim_valid)
                    ),
                }
                # scored once, after the choice is frozen
                scores = evaluate(
                    y_test, blend.predict(nn_test, mlp_test, sim_test)
                )
                runs.append({
                    "split": kind, "seed": seed, "model": f"blend_{gate}",
                    **scores,
                })

            # --- the frozen-weight control, M2's discipline ----------------
            frozen = SimilarityBlend("constant", frozen_weight)
            runs.append({
                "split": kind, "seed": seed, "model": "blend_frozen",
                **evaluate(
                    y_test, frozen.predict(nn_test, mlp_test, sim_test)
                ),
            })

            # --- isotonic recalibration of the MLP alone -------------------
            iso = IsotonicRecalibration().fit(mlp_valid, y_valid)
            runs.append({
                "split": kind, "seed": seed, "model": "mlp_recalibrated",
                **evaluate(y_test, iso.predict(mlp_test)),
            })
            # --- and of the best blend, in case both help ------------------
            best_gate = min(chosen, key=lambda g: chosen[g]["valid_rmse"])
            blend = SimilarityBlend(
                best_gate, chosen[best_gate]["midpoint"],
                chosen[best_gate]["steepness"],
            )
            iso_blend = IsotonicRecalibration().fit(
                blend.predict(nn_valid, mlp_valid, sim_valid), y_valid
            )
            runs.append({
                "split": kind, "seed": seed, "model": "blend_recalibrated",
                **evaluate(
                    y_test,
                    iso_blend.predict(blend.predict(nn_test, mlp_test, sim_test)),
                ),
            })
            blend_predictions[f"{kind}|blend_recalibrated|seed{seed}"] = (
                iso_blend.predict(blend.predict(nn_test, mlp_test, sim_test))
                .astype("float32")
            )
            blend_predictions[f"{kind}|blend_frozen|seed{seed}"] = (
                frozen.predict(nn_test, mlp_test, sim_test).astype("float32")
            )
            blend_predictions[f"{kind}|blend_constant|seed{seed}"] = (
                SimilarityBlend("constant", chosen["constant"]["midpoint"])
                .predict(nn_test, mlp_test, sim_test).astype("float32")
            )
            choices.append({
                "split": kind, "seed": seed, "best_gate": best_gate,
                "gates": chosen,
            })

        print(f"{kind:<16} gates chosen on validation: "
              + ", ".join(sorted({c['best_gate'] for c in choices
                                  if c['split'] == kind})))

    # --- is the blend's gain larger than noise? ---------------------------
    # Same rule as the ranking comparisons: paired bootstrap on the test
    # pairs, resolved only if all nine bootstrap RNG seeds agree, and each
    # resample also draws one of the five MLP seeds. RMSE this time, which is
    # the metric the claim is about.
    from dpb.metrics import robust_difference

    significance = []
    for kind in SPLIT_ORDER:
        y_test = m2[f"{kind}|y_true"].astype(float)
        nn_test = m2[f"{kind}|nearest_neighbour"].astype(float)
        seeds = sorted(int(k.rsplit("seed", 1)[1]) for k in blend_predictions
                       if k.startswith(f"{kind}|blend_frozen|seed"))
        variants = [blend_predictions[f"{kind}|blend_frozen|seed{s}"].astype(float)
                    for s in seeds]
        result = robust_difference(y_test, variants, nn_test, rmse)
        significance.append({"split": kind, "comparison":
                             "blend_frozen - nearest_neighbour", **result})
        print(f"{kind:<16} blend - nn: {result['difference_mean']:+.3f} "
              f"[{result['ci_low']:+.3f}, {result['ci_high']:+.3f}] "
              f"{'resolved' if result['resolved'] else 'unresolved'}")

    summary = _summarise(runs, np)
    payload = {
        "method": (
            "Gates chosen on validation predictions only, per split and per "
            "seed, then applied once to the same fitted model's test "
            "predictions. The constant gate is a control: it blends without "
            "using similarity, so it separates 'blending helps' from 'gating "
            "on similarity helps'."
        ),
        "grid": {
            "midpoints": list(MIDPOINTS),
            "steepnesses": list(STEEPNESSES),
            "constants": list(CONSTANTS),
        },
        "significance": significance,
        "significance_note": (
            "Paired bootstrap on test pairs, RMSE, pooling the five MLP seeds; "
            "resolved only if all nine bootstrap RNG seeds agree. Negative "
            "means the blend has LOWER error than nearest neighbour."
        ),
        "choices": choices,
        "runs": runs,
        "summary": summary,
    }
    payload["frozen_weight"] = frozen_weight
    np.savez_compressed(ASSETS / "m5_predictions.npz", **blend_predictions)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_table(summary, baselines, mlp_summary, choices, np, frozen_weight,
                 significance)
    print(f"\nwrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")
    return 0


def _summarise(runs, np) -> list[dict]:
    out = []
    models = sorted({r["model"] for r in runs})
    for kind in SPLIT_ORDER:
        for model in models:
            rows = [r for r in runs if r["split"] == kind and r["model"] == model]
            if not rows:
                continue
            entry = {"split": kind, "model": model, "seeds": len(rows),
                     "n": rows[0]["n"]}
            for metric in ("rmse", "spearman", "pearson"):
                values = np.array([r[metric] for r in rows], dtype=float)
                entry[f"{metric}_mean"] = float(values.mean())
                entry[f"{metric}_sd"] = float(values.std(ddof=1))
            out.append(entry)
    return out


def _choose_frozen_weight(m2, m3, np) -> float:
    """One constant blend weight, chosen on the random split's validation."""
    from dpb.combined import SimilarityBlend
    from dpb.metrics import rmse

    y = m2["random|valid|y_true"].astype(float)
    nn = m2["random|valid|nearest_neighbour"].astype(float)
    sim = m2["random|valid|best_similarity"].astype(float)
    seeds = sorted(int(k.rsplit("seed", 1)[1])
                   for k in m3.files if k.startswith("random|valid|mlp|seed"))
    scores = []
    for w in CONSTANTS:
        blend = SimilarityBlend("constant", w)
        per_seed = [
            rmse(y, blend.predict(
                nn, m3[f"random|valid|mlp|seed{s}"].astype(float), sim))
            for s in seeds
        ]
        scores.append((float(np.mean(per_seed)), w))
    return min(scores)[1]


def _write_table(summary, baselines, mlp_summary, choices, np,
                 frozen_weight, significance) -> None:
    def row(kind, model):
        return next(r for r in summary
                    if r["split"] == kind and r["model"] == model)

    lines = [
        "# M5 results — combining nearest neighbour and the MLP",
        "",
        "Generated by `scripts/run_combined.py`. Do not edit by hand.",
        "",
        "Every gate is chosen on that split's **validation** predictions and "
        "applied once to test. `blend_constant` is the control: it blends the "
        "two models by a fixed weight and ignores similarity entirely, so the "
        "gap between it and the similarity gates is the only evidence that "
        "**gating** — rather than plain averaging — does anything.",
        "",
        "Test RMSE, mean ± sd over five MLP seeds. The two parent models are "
        "shown for comparison; `nearest_neighbour` is deterministic.",
        "",
        "| Split | nearest neighbour | MLP | blend (constant) | blend (linear) "
        "| blend (logistic) | MLP recalibrated | blend recalibrated | "
        f"blend (frozen w={frozen_weight:.2f}) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind in SPLIT_ORDER:
        nn = baselines[(kind, "nearest_neighbour")]["rmse"]
        mlp = mlp_summary[kind]
        cells = [f"{nn:.3f}", f"{mlp['rmse_mean']:.3f}"]
        for model in ("blend_constant", "blend_linear", "blend_logistic",
                      "mlp_recalibrated", "blend_recalibrated",
                      "blend_frozen"):
            r = row(kind, model)
            cells.append(f"{r['rmse_mean']:.3f} ± {r['rmse_sd']:.3f}")
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")

    # did the similarity gates beat the constant control anywhere?
    verdicts = []
    for kind in SPLIT_ORDER:
        control = row(kind, "blend_constant")["rmse_mean"]
        best_gate = min(
            (row(kind, f"blend_{g}") for g in ("linear", "logistic")),
            key=lambda r: r["rmse_mean"],
        )
        verdicts.append({
            "split": kind,
            "control_rmse": control,
            "best_similarity_gate": best_gate["model"],
            "gate_rmse": best_gate["rmse_mean"],
            "gain_over_control": control - best_gate["rmse_mean"],
        })

    gains = [v["gain_over_control"] for v in verdicts]
    lines += [
        "",
        "## Does gating on similarity help, or is it just averaging?",
        "",
        "`blend_constant` already blends the two models; the similarity gates "
        "add only the decision of *how much* to trust each one per pair. The "
        "difference between them is therefore the whole claim.",
        "",
        "| Split | constant control | best similarity gate | gain |",
        "| --- | ---: | --- | ---: |",
    ]
    for v in verdicts:
        lines.append(
            f"| {v['split']} | {v['control_rmse']:.3f} | "
            f"{v['best_similarity_gate'].replace('blend_', '')} "
            f"{v['gate_rmse']:.3f} | {v['gain_over_control']:+.3f} |"
        )
    lines += [
        "",
        f"Gains range {min(gains):+.3f} to {max(gains):+.3f} pKd. "
        "A positive number means the similarity gate beat the constant blend.",
        "",
        "## Which gate validation picked",
        "",
        "| Split | gate chosen (by seed) |",
        "| --- | --- |",
    ]
    for kind in SPLIT_ORDER:
        picks = [c["best_gate"] for c in choices if c["split"] == kind]
        lines.append(f"| {kind} | {', '.join(picks)} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
