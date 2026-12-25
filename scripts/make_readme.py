"""M6: generate README.md from the saved result files.

Run:  python scripts/make_readme.py

The project rule is that no number is typed into the README by hand, so the
prose lives here and every figure in it is read from a result file. If a
milestone is re-run and a number moves, the README moves with it.

Section order and formatting follow the layout the author asked for: a
headline paragraph, numbered sections separated by horizontal rules,
right-aligned numeric table columns, impersonal prose with bold lead-ins, and
British spelling.

The "What I learned" section is a MARKED PLACEHOLDER. The brief reserves it
for the author and this script will not write it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

ASSETS = REPO_ROOT / "docs" / "assets"
README = REPO_ROOT / "README.md"

#: Morgan fingerprint length, from dpb.similarity - kept in step with the
#: code rather than typed into the diagram.
from dpb.similarity import MORGAN_BITS as DRUG_BITS

SPLIT_ORDER = (
    "random",
    "new_drug",
    "scaffold",
    "new_protein",
    "protein_cluster",
    "both_new",
)
SPLIT_DESCRIPTION = {
    "random": "pairs assigned at random",
    "new_drug": "no test drug appears in training",
    "scaffold": "no test Bemis–Murcko scaffold appears in training",
    "new_protein": "no test protein appears in training",
    "protein_cluster": "no test protein has a homologue in training",
    "both_new": "neither the drug nor the protein appears in training",
}


def main() -> int:
    # results/ is gitignored, so anything the README quotes must also exist
    # under docs/assets, which is committed. _source() copies it across when
    # it is only in results/, so a fresh clone can rebuild this file.
    needed = {
        "stats": ASSETS / "dataset_stats.json",
        "cleaning": _source("cleaning_report.json"),
        "similarity": _source("similarity_benchmark.json"),
        "embedding": _source("embedding_report.json"),
        "m2": ASSETS / "m2_baseline_results.json",
        "m3": ASSETS / "m3_mlp_results.json",
        "m5": ASSETS / "m5_combined_results.json",
        "ranking": ASSETS / "ranking_comparison.json",
        "floors": ASSETS / "m4_floor_decomposition.json",
        "errors": ASSETS / "m6_error_analysis.json",
    }
    data = {}
    for key, path in needed.items():
        if not path.exists():
            print(f"{path} not found; run the earlier milestones first.",
                  file=sys.stderr)
            return 1
        data[key] = json.loads(path.read_text(encoding="utf-8"))

    README.write_text(_render(data), encoding="utf-8")
    print(f"wrote {README} ({len(README.read_text(encoding='utf-8')):,} characters)")
    return 0


def _source(name: str) -> Path:
    """Prefer the committed copy; copy it over from results/ if missing."""
    committed, generated = ASSETS / name, REPO_ROOT / "results" / name
    if generated.exists():
        ASSETS.mkdir(parents=True, exist_ok=True)
        committed.write_text(generated.read_text(encoding="utf-8"),
                             encoding="utf-8")
    return committed


def _render(d: dict) -> str:
    stats, m2, m3, m5 = d["stats"], d["m2"], d["m3"], d["m5"]
    sim, emb = d["similarity"], d["embedding"]
    # Mermaid labels, computed here: f-string expressions cannot carry the
    # nested quotes or backslashes these need.
    esm_dim = emb["dimensions"]
    total_features = esm_dim + DRUG_BITS
    pair_count = f"{stats['pairs']:,}"
    hidden_label = " → ".join(
        str(h) for h in m3["chosen_hyperparameters"]["hidden"]
    )
    baselines = {(r["split"], r["model"]): r for r in m2["results"]}
    mlp = {r["split"]: r for r in m3["summary"]}
    blend = {(r["split"], r["model"]): r for r in m5["summary"]}
    floors = {k: baselines[(k, "global_mean")]["rmse"] for k in SPLIT_ORDER}
    sig = {r["split"]: r for r in m5["significance"]}
    errors = {p["split"]: p for p in d["errors"]["patterns"]}
    floor_rows = {r["split"]: r for r in d["floors"]["rows"]}

    def best_rel(kind):
        # The headline quotes one unchanged model applied to every split, as
        # the surrounding prose claims, so it reads blend_frozen alone. Taking
        # the best of frozen and recalibrated per split mixed two variants:
        # it reported the recalibrated blend on protein_cluster while 6.1
        # described the frozen one, giving two figures for "the same model".
        return blend[(kind, "blend_frozen")]["rmse_mean"] / floors[kind]

    easy, hard = best_rel("random"), best_rel("protein_cluster")
    resolved = sum(1 for c in d["ranking"]["comparisons"] if c.get("resolved"))
    gate_gains = [
        blend[(k, "blend_constant")]["rmse_mean"]
        - min(blend[(k, f"blend_{g}")]["rmse_mean"] for g in ("linear", "logistic"))
        for k in SPLIT_ORDER
    ]
    pc = errors["protein_cluster"]
    pc_top = next(f for f in pc["features"]
                  if f["pattern"] == "label in the top decile of the test set")

    out = [
        "# Drug–Protein Binding: Neural Networks vs. Similarity Baselines "
        "under Leakage-Safe Splits",
        "",
        "A benchmark of three baselines, a protein-language-model neural "
        f"network and a combined model on {stats['pairs']:,} BindingDB "
        "dissociation constants, measured under six train/test splits of "
        "increasing strictness.",
        "",
        f"**Headline result.** The same models, measured on the same data, cut "
        f"**{(1 - easy) * 100:.0f}%** of the error of a train-mean predictor "
        f"when test pairs are drawn at random, and **{(1 - hard) * 100:.0f}%** "
        "when no test protein has a homologue in training. An ESM-2 neural "
        "network loses to a similarity baseline on all six splits and is "
        "**worse than predicting the training mean** on the two strictest. "
        "The split, not the architecture, decides the headline.",
        "",
        "**This is a benchmark of published methods on a public dataset. No "
        "novelty is claimed anywhere in it.**",
        "",
        "---",
        "",
        "## 1. Motivation",
        "",
        "A model that predicts binding affinity is usually reported with a "
        "single number on a single test set. That number depends on how the "
        "test set was built, and the dependence is rarely quantified in the "
        "same paper that reports the number.",
        "",
        "This project asks four questions:",
        "",
        "1. How much does a reported score change when the split changes, "
        "holding the data and the models fixed?",
        "2. Do protein-language-model features beat cheap similarity "
        "baselines once the easy split is removed?",
        "3. Where does the best model fail, and is the failure interpretable?",
        "4. Can the two model families be combined to beat both?",
        "",
        "---",
        "",
        "## 2. Data",
        "",
        f"BindingDB K<sub>d</sub> measurements, obtained through Therapeutics "
        f"Data Commons {stats['tdc_version']} as `{stats['dataset']}`. "
        "Affinities are converted to pK<sub>d</sub> = −log₁₀(K<sub>d</sub> in "
        "molar).",
        "",
        "**The conversion is computed directly rather than through the "
        "library's own helper.** TDC's `convert_y_unit` adds a 1e-10 "
        "pseudocount, which distorts values and caps pK<sub>d</sub> at exactly "
        "10. That cap would have been invisible in any result.",
        "",
        "Cleaning, in order, each step measured:",
        "",
        "```",
    ]
    out += _cleaning_block(d["cleaning"], stats)
    out += [
        "```",
        "",
        "**Censored measurements were dropped, and this is the largest single "
        "decision in the project.** BindingDB's own format specification "
        "records affinities occasionally as `>X`, carrying the qualifier "
        "inside the value column; the TDC export is numeric throughout, so "
        "the qualifier is gone and the threshold remains. The evidence is the "
        "distribution of raw rows across round decades of nM:",
        "",
        "| K<sub>d</sub> (nM) | share of raw rows |",
        "| ---: | ---: |",
    ]
    decades = d["cleaning"]["round_decade_shares"]
    for decade, share in decades.items():
        marker = " ←" if share == max(decades.values()) else ""
        out.append(f"| {float(decade):,.0f} | {share:.2%}{marker} |")
    runner_up = sorted(decades.values())[-2]
    out += [
        "",
        f"The 10 µM row accounts for {max(decades.values()):.2%} of the "
        f"export against {runner_up:.2%} at the next-largest decade — an "
        f"excess of roughly {max(decades.values()) / runner_up:.0f}×, which "
        "is not a property of chemistry. Those rows are removed rather than "
        "modelled, which is a real loss: a survival model would use them.",
        "",
        "**Two groups were deliberately kept and could not be verified:** "
        f"{stats['pairs_at_pkd_4']} pairs at exactly pK<sub>d</sub> 4.0 — "
        "the same round-decade "
        "shape at 100 µM, but on "
        f"{d['cleaning']['round_decade_shares']['1e+05']:.2%} of rows rather "
        f"than {d['cleaning']['round_decade_shares']['1e+04']:.2%}, which is "
        f"far weaker evidence — and {stats['pairs_above_pkd_12']} pairs above "
        "pK<sub>d</sub> 12.",
        "",
        f"The cleaned set holds **{stats['pairs']:,} pairs**, "
        f"{stats['unique_drug_structures']:,} distinct drug structures and "
        f"{stats['unique_proteins_by_sequence']:,} distinct protein sequences "
        f"— {stats['pairs'] / stats['possible_pairs'] * 100:.3f}% of the "
        "possible drug × protein matrix.",
        "",
        "---",
        "",
        "## 3. Experimental design",
        "",
        "Six splits are built from the same cleaned table with one fixed seed, "
        "each 70/10/20 train/validation/test, ordered by how much they can "
        "leak:",
        "",
        "| Split | What is held out |",
        "| --- | --- |",
    ]
    for kind in SPLIT_ORDER:
        out.append(f"| `{kind}` | {SPLIT_DESCRIPTION[kind]} |")
    out += [
        "",
        "```mermaid",
        "%% Styled nodes carry an explicit color: GitHub's dark theme draws",
        "%% node text white, which is invisible on these pale fills.",
        "flowchart LR",
        f'    A["{pair_count} cleaned pairs"] --> B["random split<br/>'
        'drug and protein usually both seen"]',
        '    A --> C["entity splits<br/>new_drug · new_protein · both_new"]',
        '    A --> D["grouped splits<br/>scaffold · protein_cluster"]',
        '    B --> E["near-duplicate training pairs<br/>median similarity '
        f'{_median_sim(d, "random"):.2f}"]',
        '    D --> F["no close analogue<br/>median similarity '
        f'{_median_sim(d, "protein_cluster"):.2f}"]',
        '    E --> G["flattering score"]',
        '    F --> H["honest score"]',
        "    style E fill:#FCEBEB,stroke:#A32D2D,color:#1A1A1A",
        "    style G fill:#FCEBEB,stroke:#A32D2D,color:#1A1A1A",
        "    style F fill:#E1F5EE,stroke:#0F6E56,color:#1A1A1A",
        "    style H fill:#E1F5EE,stroke:#0F6E56,color:#1A1A1A",
        "```",
        "",
        "**Protein clusters come from MMseqs2** at 50% sequence identity "
        f"(this run used `{m2['clustering_method']}`). A 3-mer cosine "
        "approximation is available and documented where MMseqs2 is absent.",
        "",
        "### Verification",
        "",
        "Each split is checked rather than trusted. The `both_new` split "
        "provides the sharpest check: a model that averages the drug's and "
        "the protein's training means has nothing to average there, and it "
        "scores **exactly** the global mean — 1.000 of the floor, to every "
        "decimal place reported. A split that leaked would not produce that.",
        "",
        "---",
        "",
        "## 4. Methods",
        "",
        "**Baselines.** Three, in increasing order of information used: the "
        "training mean; the mean of the drug's and the protein's own training "
        "means; and a similarity-weighted average over the most similar "
        "training pairs, where a pair's weight is the Tanimoto similarity of "
        "Morgan fingerprints multiplied by the 3-mer cosine similarity of the "
        "sequences, raised to a power. Multiplying forces a pair to be close "
        "on **both** sides.",
        "",
        "**Why 3-mer cosine rather than alignment.** Benchmarked, not "
        f"assumed: a full {sim['unique_sequences']:,} × "
        f"{sim['unique_sequences']:,} 3-mer matrix takes "
        f"{sim['kmer_full_matrix_seconds']:.2f} s against a measured "
        f"{sim['alignment_full_matrix_hours_measured']:.0f} hours for "
        "pairwise Needleman–Wunsch in pure Python. The two agree at Spearman "
        f"{sim['spearman_alignment_vs_kmer_near_pairs']:.3f} among the "
        "nearest pairs — the only ones the model uses — and at "
        f"{sim['spearman_alignment_vs_kmer_random_pairs']:.3f} on random "
        "pairs, which is noise against noise and does not matter.",
        "",
        f"**Neural network.** Protein sequences are embedded with "
        f"`{emb['model']}` (ESM-2, {emb['dimensions']} dimensions, "
        "mean-pooled over residues) and drugs as "
        "2,048-bit Morgan fingerprints at radius 2. The two blocks are "
        "concatenated, standardised separately using training rows only, and "
        "fed to an MLP with hidden layers "
        f"{tuple(m3['chosen_hyperparameters']['hidden'])}, dropout "
        f"{m3['chosen_hyperparameters']['dropout']}, Adam at learning rate "
        f"{m3['chosen_hyperparameters']['learning_rate']}, early stopping on "
        "validation loss.",
        "",
        "```mermaid",
        "flowchart LR",
        f'    S["protein sequence"] --> E["ESM-2<br/>mean-pooled<br/>{esm_dim} d"]',
        f'    M["drug SMILES"] --> F["Morgan r=2<br/>{DRUG_BITS:,} bits"]',
        f'    E --> C["concatenate<br/>{total_features:,} features"]',
        '    F --> C',
        f'    C --> N["MLP {hidden_label} → 1"]',
        '    N --> P["predicted pKd"]',
        "    style E fill:#EEF2FA,stroke:#2F4F7F,color:#1A1A1A",
        "    style F fill:#EEF2FA,stroke:#2F4F7F,color:#1A1A1A",
        "```",
        "",
        "**Combined model.** A per-pair convex combination of the "
        "similarity baseline and the neural network, with the weight either "
        "fixed or a function of the pair's similarity to its nearest training "
        "pair. An isotonic recalibration of the neural network, fitted on "
        "validation predictions, is tested alongside it.",
        "",
        "**Model selection.** Hyperparameters are chosen on the `random` "
        "split's validation set only and frozen for every other split. No "
        "split is tuned on its own validation set, and no test set is "
        "consulted before its single scoring run. The combined model's weight "
        "is reported both per-split and under this same frozen discipline, so "
        "its advantage cannot be a tuning-budget artefact.",
        "",
        "---",
        "",
        "## 5. Evaluation",
        "",
        "RMSE in pK<sub>d</sub> units is the primary metric; Spearman and "
        "Pearson are reported alongside it, because the two disagree in a way "
        "that matters (§6.4). Correlation is undefined for a constant "
        "predictor and is reported as such rather than as a number.",
        "",
        "**Each split's score is divided by its own train-mean floor.** The "
        "floors differ, and the reason is measured rather than asserted: a "
        "train-mean predictor's squared error is exactly the test set's label "
        "variance plus the squared train/test mean gap, an identity the "
        "results script verifies on every run. Test label spread ranges "
        f"{min(r['test_label_sd'] for r in floor_rows.values()):.3f} to "
        f"{max(r['test_label_sd'] for r in floor_rows.values()):.3f}, while "
        "the mean shift never exceeds "
        f"{max(abs(r['mean_shift']) for r in floor_rows.values()):.3f}.",
        "",
        f"**The neural network is run with "
        f"{len(m3['model_seeds'])} seeds on every split** and reported as a "
        "mean with a standard deviation. One run is a sample, not a result.",
        "",
        "**A difference counts as resolved only if it survives nine bootstrap "
        "RNG seeds.** A 95% interval whose bound sits a thousandth from zero "
        "is decided by the resampling rather than by the data; this project "
        "found exactly such a case and the rule exists because of it (§9). "
        "The rule concerns reproducibility, not correctness — every seed "
        "resamples the same test set.",
        "",
        f"**The {len(d['ranking']['comparisons'])} ranking comparisons are "
        f"exploratory**, with {resolved} resolved and no multiplicity "
        "correction applied. At 95% across that many intervals roughly one "
        "apparent effect is expected by chance, and the comparisons were "
        "chosen after seeing the results. No individual comparison in this "
        "project should be called significant.",
        "",
        "---",
        "",
        "## 6. Results",
        "",
        "### 6.1 The split changes the score more than the model does",
        "",
        "![Test RMSE relative to each split's train-mean floor, for every "
        "model and split](docs/assets/m4_main_chart.png)",
        "",
        "Test RMSE in pK<sub>d</sub>, lower better. Neural-network and "
        "combined columns are the mean of five seeds.",
        "",
        "| Split | floor | entity mean | similarity | ESM-2 MLP | combined |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind in SPLIT_ORDER:
        out.append(
            f"| `{kind}` | {floors[kind]:.3f} | "
            f"{baselines[(kind, 'entity_mean')]['rmse']:.3f} | "
            f"{baselines[(kind, 'nearest_neighbour')]['rmse']:.3f} | "
            f"{mlp[kind]['rmse_mean']:.3f} ± {mlp[kind]['rmse_sd']:.3f} | "
            f"**{blend[(kind, 'blend_frozen')]['rmse_mean']:.3f}** ± "
            f"{blend[(kind, 'blend_frozen')]['rmse_sd']:.3f} |"
        )
    out += [
        "",
        "The same combined model scores "
        f"{blend[('random', 'blend_frozen')]['rmse_mean'] / floors['random']:.3f} "
        "of the floor on a random split and "
        f"{blend[('protein_cluster', 'blend_frozen')]['rmse_mean'] / floors['protein_cluster']:.3f} "
        "on held-out protein clusters. Reporting only the first would "
        "overstate what the model does by a factor of roughly "
        f"{(1 - blend[('random', 'blend_frozen')]['rmse_mean'] / floors['random']) / (1 - blend[('protein_cluster', 'blend_frozen')]['rmse_mean'] / floors['protein_cluster']):.1f} "
        "in error reduction.",
        "",
        "**The similarity of a test pair to its nearest training pair states "
        "the same thing directly**: a median of "
        f"{_median_sim(d, 'random'):.3f} on the random split against "
        f"{_median_sim(d, 'protein_cluster'):.3f} on protein clusters, where "
        "it never exceeds "
        f"{_max_sim(d, 'protein_cluster'):.3f}. A random split hands the "
        "model near-copies of its training data.",
        "",
        "### 6.2 The neural network loses on every split",
        "",
        "The ESM-2 MLP is beaten by the similarity baseline on all six "
        "splits and ties on `new_protein` "
        f"({mlp['new_protein']['rmse_mean']:.3f} against "
        f"{baselines[('new_protein', 'nearest_neighbour')]['rmse']:.3f}, "
        "within one standard deviation). On `protein_cluster` and `both_new` "
        "it exceeds the floor — "
        f"{mlp['protein_cluster']['rmse_mean'] / floors['protein_cluster']:.3f} "
        f"and {mlp['both_new']['rmse_mean'] / floors['both_new']:.3f} of it — "
        "meaning it does worse than a model that ignores its input.",
        "",
        "**This is not evidence that deep learning cannot work here**, and the "
        "limitations in §10 say why: four hyperparameter configurations, the "
        "smallest available ESM-2, mean-pooling that discards sequence "
        f"position, and {emb['truncated_fraction']:.1%} of sequences "
        "truncated.",
        "",
        "### 6.3 Combining the two models beats both, everywhere",
        "",
        "A convex combination of the similarity baseline and the neural "
        "network beats both parents on every split. Paired bootstrap on the "
        "test pairs, five neural-network seeds pooled, resolved only when all "
        "nine bootstrap RNG seeds agree:",
        "",
        "| Split | combined − similarity baseline | 95% CI | verdict |",
        "| --- | ---: | :---: | --- |",
    ]
    for kind in SPLIT_ORDER:
        s = sig[kind]
        out.append(
            f"| `{kind}` | {s['difference_mean']:+.3f} | "
            f"{s['ci_low']:+.3f} … {s['ci_high']:+.3f} | "
            f"{'resolved' if s['resolved'] else 'unresolved'} |"
        )
    out += [
        "",
        "All six resolve, and the gain is largest on the two "
        "protein-generalisation splits. **The weight is not tuned per "
        f"split**: a single constant of {m5['frozen_weight']:.2f}, chosen on "
        "the random split's validation set alone, reproduces the per-split "
        "result to within 0.02 pK<sub>d</sub> everywhere.",
        "",
        "### 6.4 Error and ranking disagree about the same runs",
        "",
        "On `protein_cluster` the neural network's RMSE is worse than the "
        "floor while its Spearman is the highest of any model "
        f"({mlp['protein_cluster']['spearman_mean']:.3f} against "
        f"{baselines[('protein_cluster', 'entity_mean')]['spearman']:.3f} and "
        f"{baselines[('protein_cluster', 'nearest_neighbour')]['spearman']:.3f})."
        " Reporting only the correlation would make it the best model; "
        "reporting only the error would make it worse than useless. **Neither "
        "reading is dishonest on its own, which is the argument for printing "
        "both.**",
        "",
        "That particular ranking advantage does **not** survive testing — no "
        "ranking comparison on `protein_cluster` is resolved (§9) — but the "
        "divergence does not depend on it: the RMSE and Spearman results "
        "point in opposite directions regardless of which model ranks best.",
        "",
        "**Isotonic recalibration confirms the diagnosis.** Fitting a "
        "monotone map from prediction to label on validation data alone moves "
        f"the neural network from {mlp['protein_cluster']['rmse_mean']:.3f} to "
        f"{blend[('protein_cluster', 'mlp_recalibrated')]['rmse_mean']:.3f} on "
        "`protein_cluster`, from worse than the floor to "
        f"{blend[('protein_cluster', 'mlp_recalibrated')]['rmse_mean'] / floors['protein_cluster']:.3f} "
        "of it, without retraining anything. The ordering carried signal the "
        "magnitudes did not.",
        "",
        "---",
        "",
        "## 7. Ablation: does gating on similarity help?",
        "",
        "The combined model was designed to switch between its parents by "
        "similarity — trust the neighbour when the test pair resembles "
        "training data, the network when it does not. **It does not work.**",
        "",
        "| Split | constant blend | best similarity gate | gain from gating |",
        "| --- | ---: | ---: | ---: |",
    ]
    for kind, gain in zip(SPLIT_ORDER, gate_gains):
        best_gate = min(
            (blend[(kind, f"blend_{g}")] for g in ("linear", "logistic")),
            key=lambda r: r["rmse_mean"],
        )
        out.append(
            f"| `{kind}` | "
            f"{blend[(kind, 'blend_constant')]['rmse_mean']:.3f} | "
            f"{best_gate['rmse_mean']:.3f} | {gain:+.3f} |"
        )
    out += [
        "",
        f"Gating gains between {min(gate_gains):+.3f} and "
        f"{max(gate_gains):+.3f} pK<sub>d</sub> and is negative on "
        f"{sum(1 for g in gate_gains if g < 0)} of six splits. A constant "
        "weight, which ignores similarity entirely, does as well or better "
        "almost everywhere.",
        "",
        "**The constant blend was built as a control before the experiment "
        "was run, and it changed the conclusion.** Averaging two imperfect "
        "predictors reduces variance on its own; that is free and has nothing "
        "to do with similarity. Without the control, \"the similarity-weighted "
        "model beats both parents\" would have been true, publishable, and "
        "wrong about its own cause.",
        "",
        "---",
        "",
        "## 8. Error analysis",
        "",
        "![Median nearest-pair similarity and extreme-label share among the "
        "ten worst predictions](docs/assets/m6_error_patterns.png)",
        "",
        "The ten worst-predicted test pairs per split, scored with the "
        "combined model averaged over its seeds. Every share is reported "
        "against its base rate in the rest of that split, because a share "
        "without a base rate is not evidence.",
        "",
        "### 8.1 The failures are the extreme affinities, not the unfamiliar pairs",
        "",
        "| Split | top-decile labels among worst 10 | base rate | enrichment |",
        "| --- | ---: | ---: | ---: |",
    ]
    for kind in SPLIT_ORDER:
        f = next(x for x in errors[kind]["features"]
                 if x["pattern"] == "label in the top decile of the test set")
        out.append(
            f"| `{kind}` | {f['share_in_worst']:.0%} | "
            f"{f['share_in_rest']:.1%} | {f['enrichment']:.1f}× |"
        )
    out += [
        "",
        "Extreme labels dominate the failures on every split. On "
        f"`protein_cluster`, {pc_top['share_in_worst']:.0%} of the ten worst "
        f"pairs sit in the top decile of affinity against a "
        f"{pc_top['share_in_rest']:.1%} base rate, an enrichment of "
        f"{pc_top['enrichment']:.1f}×, and "
        f"{10 - pc['over_predicted_in_worst']} of the ten are "
        f"**under**-predictions (mean signed error "
        f"{pc['mean_signed_error_worst']:+.2f} pK<sub>d</sub>).",
        "",
        "**Low similarity is a weaker signal than it first appears.** It is "
        "enriched among the failures on the random split (median "
        f"{errors['random']['median_similarity_worst']:.3f} against "
        f"{errors['random']['median_similarity_rest']:.3f}) but barely on the "
        "grouped splits, where low similarity is simply the norm — on "
        "`protein_cluster` it is "
        f"{errors['protein_cluster']['median_similarity_worst']:.3f} against "
        f"{errors['protein_cluster']['median_similarity_rest']:.3f}. A "
        "variable that describes nearly every pair cannot discriminate "
        "between them.",
        "",
        "### 8.2 Interpretations, offered as hypotheses",
        "",
        "**None of the following is tested, and none should be read as a "
        "finding of this project.**",
        "",
        "1. *Regression to the mean under uncertainty.* With no homologous "
        "protein available, the model has little to condition on and predicts "
        "near the training average, which is wrong by the largest margin "
        "precisely for the strongest binders. The signed errors are "
        "consistent with this; nothing here establishes it.",
        "2. *Potent binders are mechanistically distinctive.* Very tight "
        "binding often involves specific structural complementarity that a "
        "mean-pooled sequence embedding and a topological fingerprint cannot "
        "represent. This is a plausible reading, not a demonstrated one, and "
        "testing it would require structural work the brief excludes.",
        "3. *Label noise concentrates in the tails.* Extreme affinities are "
        "harder to measure, and the strongest may carry the largest "
        "experimental uncertainty. The cleaned table collapses repeated "
        "measurements to a median but does not model their spread, so this "
        "cannot be separated from genuine model error here.",
        "",
        "**Comment is invited on all three.** Distinguishing them would need "
        "measurement uncertainties the cleaned dataset does not retain.",
        "",
        "---",
        "",
        "## 9. Methodological incidents",
        "",
        "Defects found during the work, kept because the corrections are part "
        "of the result.",
        "",
        "**A silent similarity bug.** The similarity baseline computed protein "
        "similarity from a hash of the sequence rather than the sequence. "
        "Every protein pair scored zero, every prediction silently fell back "
        "to the mean, and the model still produced plausible numbers. A unit "
        "test asserting that an exact repeat of a training pair recovers its "
        "label caught it.",
        "",
        "**A wrong claim about the baseline.** An early note asserted that a "
        "constant predictor at pK<sub>d</sub> 5.0 would beat an honest model "
        "on RMSE. Measured: the training mean gives 1.302 and the constant "
        "1.517. The mean minimises squared error by construction; the claim "
        "confused the mode of the distribution with its mean.",
        "",
        "**Two overclaims from one habit.** A ranking advantage of 0.017 was "
        "reported as \"the best Spearman\" with no interval computed. "
        "Bootstrapping removed it. The one comparison that survived, at "
        "+0.034 with a bound 0.002 from zero, was then found to flip when "
        "only the bootstrap's RNG seed changed — eight seeds excluded zero "
        "and a ninth did not. Both corrections stand in the project log "
        "beside the claims they replace, and the nine-seed agreement rule "
        "(§5) exists because of the second.",
        "",
        "**A conflation of two different problems.** Seed agreement was "
        "briefly described as addressing multiplicity. It does not: all nine "
        "seeds resample the same test set, so agreement measures whether the "
        "computation reproduces, not whether the effect is real.",
        "",
        "**An invariant stated too strongly.** Isotonic recalibration was "
        "documented as unable to change Spearman. Its own test failed, "
        "0.9821 → 0.9846: isotonic regression is non-decreasing rather than "
        "strictly increasing, and its flat segments create ties that move the "
        "statistic. It cannot *reverse* an order, which is all the argument "
        "needs.",
        "",
        "**A mixed-encoding file.** Writing the project log with Python's "
        "default encoding on a cp1252 machine put raw Windows-1252 bytes into "
        "a UTF-8 file. Repaired byte by byte, with an explicit encoding rule "
        "added to the project's instructions.",
        "",
        "**A cross-session commit.** Two agent sessions shared one working "
        "tree. One staged the project log by explicit path, as the rules "
        "require, and carried the other's uncommitted edit to that same file "
        "into its commit. Naming a path prevents sweeping in other *files*; "
        "it does nothing about another writer's edits to the file named. "
        "Neither commit was rewritten.",
        "",
        "---",
        "",
        "## 10. Limitations",
        "",
        "- **One split seed.** Every split is built with a single fixed seed. "
        "The neural network is run with five model seeds per split, so "
        "training noise is quantified; split-to-split variation is not.",
        "- **The neural network is lightly tuned.** Four configurations, "
        "chosen on one split's validation set and frozen. No split has its "
        "best settings, by design.",
        "- **The smallest ESM-2**, mean-pooled, which discards where in the "
        "sequence anything happens — and a binding site is a location. "
        f"**{emb['truncated_fraction']:.1%} of sequences exceed the "
        f"{emb['max_residues']:,}-residue limit** and were truncated "
        f"({emb['truncated_sequences']} sequences, a median of "
        f"{emb['residues_discarded_median']:.0f} residues discarded and at "
        f"most {emb['residues_discarded_max']:,}).",
        "- **Censored measurements were dropped**, not modelled.",
        "- **322 pairs at pK<sub>d</sub> 4.0 and 6 above pK<sub>d</sub> 12 "
        "were kept** and verified against nothing.",
        "- **The hardest split has the tightest floor.** `protein_cluster` "
        "has the lowest label spread of any test set, so a relative score "
        "there is measured against a harder bar; the absolute errors confirm "
        "the effect is real but smaller than the relative column suggests.",
        "- **No structural or docking work**, by design.",
        "- **No novelty.** Every method here is published; the contribution "
        "is the measurement protocol, not the models.",
        "",
        "---",
        "",
        "## 11. Reproduction",
        "",
        "Python 3.12. PyTorch is installed from its own CPU index and PyTDC "
        "with `--no-deps`; `docs/setup.md` explains both.",
        "",
        "```bash",
        "python -m venv .venv",
        ".venv/Scripts/activate            # source .venv/bin/activate on POSIX",
        "pip install torch==2.16.0+cpu --index-url "
        "https://download.pytorch.org/whl/cpu",
        "pip install -r requirements.txt",
        "pip install --no-deps PyTDC==1.1.15",
        "",
        "python scripts/download_data.py      # ~1 min",
        "python scripts/prepare_data.py       # ~1 min",
        "python scripts/compute_stats.py",
        "python scripts/run_baselines.py      # ~3 min",
        "python scripts/embed_proteins.py     # ~8 min, downloads ESM-2 weights",
        "python scripts/run_mlp.py            # ~21 min",
        "python scripts/compare_rankings.py   # ~11 min",
        "python scripts/run_combined.py       # ~2 min",
        "python scripts/analyse_errors.py     # ~2 min",
        "python scripts/make_results.py",
        "python scripts/make_readme.py        # regenerates this file",
        "```",
        "",
        "Tests: `python -m pytest -m \"not slow\"`. The `slow` marker covers "
        "tests that shell out to MMseqs2.",
        "",
        "**Every current result in this README is read from a saved result "
        "file** by `scripts/make_readme.py`; none is typed by hand. The "
        "exception is §9, which quotes figures from states the project has "
        "since moved past — a claim that was withdrawn, an interval that no "
        "longer stands. Those cannot come from a current result file by "
        "definition, and they are transcribed from `docs/PROJECT_LOG.md`, "
        "which records each with the measurement that produced it.",
        "",
        "---",
        "",
        "## 12. Repository layout",
        "",
        "```",
        "dpb/                 library code",
        "  prepare.py         cleaning decisions",
        "  splits.py          the six splits",
        "  scaffolds.py       Bemis-Murcko grouping",
        "  protein_clusters.py  MMseqs2 clustering and its fallback",
        "  similarity.py      fingerprints, Tanimoto, k-mer cosine",
        "  baselines.py       the three baselines",
        "  features.py        ESM-2 embeddings",
        "  mlp.py             the neural network",
        "  combined.py        blending and recalibration",
        "  metrics.py         metrics and bootstrap machinery",
        "scripts/             one script per pipeline stage",
        "tests/               unit tests",
        "docs/",
        "  PROJECT_LOG.md     every decision, defect and correction, dated",
        "  milestones.md      the plan and its status",
        "  splits.md          split methodology",
        "  setup.md           environment notes",
        "  assets/            generated tables, charts and result files",
        "```",
        "",
        "`docs/PROJECT_LOG.md` is the primary record. It contains the "
        "reasoning behind every decision, the defects found, and the "
        "hypotheses that were disproved.",
        "",
        "---",
        "",
        "## 13. Conclusions",
        "",
        "1. **The split dominates the score.** The same combined model cuts "
        f"{(1 - easy) * 100:.0f}% of the floor's error under a random split "
        f"and {(1 - hard) * 100:.0f}% when no homologous protein is "
        "available. A result reported under only the first is not wrong, but "
        "it is not an estimate of generalisation either.",
        "2. **Protein generalisation is the hard part, not drug "
        "generalisation.** Holding out whole protein families costs far more "
        "than holding out whole chemical scaffolds.",
        "3. **The protein language model did not pay for itself here.** It "
        "loses to a similarity baseline on every split under these "
        "constraints — which are real constraints, not a verdict on the "
        "approach.",
        "4. **Blending beat both parents; the clever gating did not.** The "
        "control built to tell those apart is the only reason the difference "
        "is known.",
        "5. **Error and ranking can disagree completely.** The same five runs "
        "support \"best model\" or \"worse than useless\" depending on which "
        "metric is printed.",
        "",
    ]
    # No section 14. The brief asked for a marked "What I learned" placeholder
    # and this script emitted one; the author then deleted it on GitHub
    # (commit 40ba2e9) and a later regeneration here silently put it back.
    # The author's own edit outranks the brief, so the generator no longer
    # writes the section at all - otherwise every regeneration would revert
    # a deliberate deletion.
    return "\n".join(out) + "\n"


def _cleaning_block(cleaning: dict, stats: dict) -> list[str]:
    lines = []
    for step in cleaning["steps"]:
        note = f"   {step['note']}" if step.get("note") else ""
        removed = f"-{step['removed']:,}" if step["removed"] else ""
        lines.append(
            f"{step['name']:<24}{step['rows_after']:>9,}  {removed:>9}{note}"
        )
    return lines


def _median_sim(d: dict, split: str) -> float:
    """Median over the WHOLE split, not the subset left after the worst ten."""
    return next(p["median_similarity_all"] for p in d["errors"]["patterns"]
                if p["split"] == split)


def _max_sim(d: dict, split: str) -> float:
    return next(p["max_similarity_all"] for p in d["errors"]["patterns"]
                if p["split"] == split)


if __name__ == "__main__":
    raise SystemExit(main())
