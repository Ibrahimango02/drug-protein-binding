# Drug–Protein Binding Affinity: Protein Language Model Embeddings vs. Similarity Baselines under Leakage-Controlled Splits

A benchmark of three baselines, a protein-language-model neural network and a combined model on 25,224 BindingDB dissociation constants, measured under six train/test splits of increasing strictness.

**Headline result.** The same models, measured on the same data, cut **43%** of the error of a train-mean predictor when test pairs are drawn at random, and **11%** when no test protein has a homologue in training. An ESM-2 neural network loses to a similarity baseline on all six splits and is **worse than predicting the training mean** on the two strictest. The split, not the architecture, decides the headline.

**This is a benchmark of published methods on a public dataset. No novelty is claimed anywhere in it.**

---

## 1. Motivation

A model that predicts binding affinity is usually reported with a single number on a single test set. That number depends on how the test set was built, and the dependence is rarely quantified in the same paper that reports the number.

This project asks four questions:

1. How much does a reported score change when the split changes, holding the data and the models fixed?
2. Do protein-language-model features beat cheap similarity baselines once the easy split is removed?
3. Where does the best model fail, and is the failure interpretable?
4. Can the two model families be combined to beat both?

---

## 2. Data

BindingDB K<sub>d</sub> measurements, obtained through Therapeutics Data Commons 1.1.15 as `BindingDB_Kd (TDC, DTI task)`. Affinities are converted to pK<sub>d</sub> = −log₁₀(K<sub>d</sub> in molar).

**The conversion is computed directly rather than through the library's own helper.** TDC's `convert_y_unit` adds a 1e-10 pseudocount, which distorts values and caps pK<sub>d</sub> at exactly 10. That cap would have been invisible in any result.

Cleaning, in order, each step measured:

```
raw                        66,434              as TDC wrote it
drop_identical_rows        52,274    -14,160   all five columns equal
drop_non_positive_kd       52,272         -2   pKd undefined
drop_assay_ceiling         52,239        -33   Kd >= 1e+07 nM
drop_censored_10um         30,055    -22,184   Kd == 1e+04 nM screening cut-off
collapse_duplicate_pairs   25,224     -4,831   median pKd per pair
high_pkd                   25,224              kept, undecided
```

**Censored measurements were dropped, and this is the largest single decision in the project.** BindingDB's own format specification records affinities occasionally as `>X`, carrying the qualifier inside the value column; the TDC export is numeric throughout, so the qualifier is gone and the threshold remains. The evidence is the distribution of raw rows across round decades of nM:

| K<sub>d</sub> (nM) | share of raw rows |
| ---: | ---: |
| 1 | 1.91% |
| 10 | 0.29% |
| 100 | 0.31% |
| 1,000 | 1.14% |
| 10,000 | 48.48% ← |
| 100,000 | 0.74% |
| 1,000,000 | 0.13% |
| 10,000,000 | 0.05% |

The 10 µM row accounts for 48.48% of the export against 1.91% at the next-largest decade — an excess of roughly 25×, which is not a property of chemistry. Those rows are removed rather than modelled, which is a real loss: a survival model would use them.

**Two groups were deliberately kept and could not be verified:** 322 pairs at exactly pK<sub>d</sub> 4.0 — the same round-decade shape at 100 µM, but on 0.74% of rows rather than 48.48%, which is far weaker evidence — and 6 pairs above pK<sub>d</sub> 12.

The cleaned set holds **25,224 pairs**, 10,550 distinct drug structures and 1,409 distinct protein sequences — 0.170% of the possible drug × protein matrix.

---

## 3. Experimental design

Six splits are built from the same cleaned table with one fixed seed, each 70/10/20 train/validation/test, ordered by how much they can leak:

| Split | What is held out |
| --- | --- |
| `random` | pairs assigned at random |
| `new_drug` | no test drug appears in training |
| `scaffold` | no test Bemis–Murcko scaffold appears in training |
| `new_protein` | no test protein appears in training |
| `protein_cluster` | no test protein has a homologue in training |
| `both_new` | neither the drug nor the protein appears in training |

```mermaid
%% Styled nodes carry an explicit color: GitHub's dark theme draws
%% node text white, which is invisible on these pale fills.
flowchart LR
    A["25,224 cleaned pairs"] --> B["random split<br/>drug and protein usually both seen"]
    A --> C["entity splits<br/>new_drug · new_protein · both_new"]
    A --> D["grouped splits<br/>scaffold · protein_cluster"]
    B --> E["near-duplicate training pairs<br/>median similarity 0.67"]
    D --> F["no close analogue<br/>median similarity 0.13"]
    E --> G["flattering score"]
    F --> H["honest score"]
    style E fill:#FCEBEB,stroke:#A32D2D,color:#1A1A1A
    style G fill:#FCEBEB,stroke:#A32D2D,color:#1A1A1A
    style F fill:#E1F5EE,stroke:#0F6E56,color:#1A1A1A
    style H fill:#E1F5EE,stroke:#0F6E56,color:#1A1A1A
```

**Protein clusters come from MMseqs2** at 50% sequence identity (this run used `mmseqs`). A 3-mer cosine approximation is available and documented where MMseqs2 is absent.

### Verification

Each split is checked rather than trusted. The `both_new` split provides the sharpest check: a model that averages the drug's and the protein's training means has nothing to average there, and it scores **exactly** the global mean — 1.000 of the floor, to every decimal place reported. A split that leaked would not produce that.

---

## 4. Methods

**Baselines.** Three, in increasing order of information used: the training mean; the mean of the drug's and the protein's own training means; and a similarity-weighted average over the most similar training pairs, where a pair's weight is the Tanimoto similarity of Morgan fingerprints multiplied by the 3-mer cosine similarity of the sequences, raised to a power. Multiplying forces a pair to be close on **both** sides.

**Why 3-mer cosine rather than alignment.** Benchmarked, not assumed: a full 1,409 × 1,409 3-mer matrix takes 0.83 s against a measured 32 hours for pairwise Needleman–Wunsch in pure Python. The two agree at Spearman 0.973 among the nearest pairs — the only ones the model uses — and at 0.325 on random pairs, which is noise against noise and does not matter.

**Neural network.** Protein sequences are embedded with `esm2_t6_8M_UR50D` (ESM-2, 320 dimensions, mean-pooled over residues) and drugs as 2,048-bit Morgan fingerprints at radius 2. The two blocks are concatenated, standardised separately using training rows only, and fed to an MLP with hidden layers (512, 128), dropout 0.1, Adam at learning rate 0.001, early stopping on validation loss.

```mermaid
flowchart LR
    S["protein sequence"] --> E["ESM-2<br/>mean-pooled<br/>320 d"]
    M["drug SMILES"] --> F["Morgan r=2<br/>2,048 bits"]
    E --> C["concatenate<br/>2,368 features"]
    F --> C
    C --> N["MLP 512 → 128 → 1"]
    N --> P["predicted pKd"]
    style E fill:#EEF2FA,stroke:#2F4F7F,color:#1A1A1A
    style F fill:#EEF2FA,stroke:#2F4F7F,color:#1A1A1A
```

**Combined model.** A per-pair convex combination of the similarity baseline and the neural network, with the weight either fixed or a function of the pair's similarity to its nearest training pair. An isotonic recalibration of the neural network, fitted on validation predictions, is tested alongside it.

**Model selection.** Hyperparameters are chosen on the `random` split's validation set only and frozen for every other split. No split is tuned on its own validation set, and no test set is consulted before its single scoring run. The combined model's weight is reported both per-split and under this same frozen discipline, so its advantage cannot be a tuning-budget artefact.

---

## 5. Evaluation

RMSE in pK<sub>d</sub> units is the primary metric; Spearman and Pearson are reported alongside it, because the two disagree in a way that matters (§6.4). Correlation is undefined for a constant predictor and is reported as such rather than as a number.

**Each split's score is divided by its own train-mean floor.** The floors differ, and the reason is measured rather than asserted: a train-mean predictor's squared error is exactly the test set's label variance plus the squared train/test mean gap, an identity the results script verifies on every run. Test label spread ranges 1.302 to 1.519, while the mean shift never exceeds 0.276.

**The neural network is run with 5 seeds on every split** and reported as a mean with a standard deviation. One run is a sample, not a result.

**A difference counts as resolved only if it survives nine bootstrap RNG seeds.** A 95% interval whose bound sits a thousandth from zero is decided by the resampling rather than by the data; this project found exactly such a case and the rule exists because of it (§9). The rule concerns reproducibility, not correctness — every seed resamples the same test set.

**The 18 ranking comparisons are exploratory**, with 9 resolved and no multiplicity correction applied. At 95% across that many intervals roughly one apparent effect is expected by chance, and the comparisons were chosen after seeing the results. No individual comparison in this project should be called significant.

---

## 6. Results

### 6.1 The split changes the score more than the model does

![Test RMSE relative to each split's train-mean floor, for every model and split](docs/assets/m4_main_chart.png)

Test RMSE in pK<sub>d</sub>, lower better. Neural-network and combined columns are the mean of five seeds.

| Split | floor | entity mean | similarity | ESM-2 MLP | combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random` | 1.515 | 1.127 | 0.909 | 0.980 ± 0.009 | **0.869** ± 0.002 |
| `new_drug` | 1.521 | 1.228 | 1.022 | 1.316 ± 0.045 | **0.997** ± 0.007 |
| `scaffold` | 1.487 | 1.200 | 1.069 | 1.348 ± 0.022 | **1.034** ± 0.005 |
| `new_protein` | 1.474 | 1.325 | 1.317 | 1.315 ± 0.044 | **1.232** ± 0.010 |
| `protein_cluster` | 1.331 | 1.237 | 1.325 | 1.370 ± 0.037 | **1.236** ± 0.014 |
| `both_new` | 1.460 | 1.460 | 1.364 | 1.587 ± 0.037 | **1.315** ± 0.008 |

The same combined model scores 0.574 of the floor on a random split and 0.928 on held-out protein clusters. Reporting only the first would overstate what the model does by a factor of roughly 5.9 in error reduction.

**The similarity of a test pair to its nearest training pair states the same thing directly**: a median of 0.673 on the random split against 0.132 on protein clusters, where it never exceeds 0.601. A random split hands the model near-copies of its training data.

### 6.2 The neural network loses on every split

The ESM-2 MLP is beaten by the similarity baseline on all six splits and ties on `new_protein` (1.315 against 1.317, within one standard deviation). On `protein_cluster` and `both_new` it exceeds the floor — 1.030 and 1.087 of it — meaning it does worse than a model that ignores its input.

**This is not evidence that deep learning cannot work here**, and the limitations in §10 say why: four hyperparameter configurations, the smallest available ESM-2, mean-pooling that discards sequence position, and 12.1% of sequences truncated.

### 6.3 Combining the two models beats both, everywhere

A convex combination of the similarity baseline and the neural network beats both parents on every split. Paired bootstrap on the test pairs, five neural-network seeds pooled, resolved only when all nine bootstrap RNG seeds agree:

| Split | combined − similarity baseline | 95% CI | verdict |
| --- | ---: | :---: | --- |
| `random` | -0.039 | -0.049 … -0.030 | resolved |
| `new_drug` | -0.025 | -0.041 … -0.008 | resolved |
| `scaffold` | -0.035 | -0.049 … -0.020 | resolved |
| `new_protein` | -0.085 | -0.101 … -0.062 | resolved |
| `protein_cluster` | -0.090 | -0.116 … -0.067 | resolved |
| `both_new` | -0.049 | -0.079 … -0.018 | resolved |

All six resolve, and the gain is largest on the two protein-generalisation splits. **The weight is not tuned per split**: a single constant of 0.70, chosen on the random split's validation set alone, reproduces the per-split result to within 0.02 pK<sub>d</sub> everywhere.

### 6.4 Error and ranking disagree about the same runs

On `protein_cluster` the neural network's RMSE is worse than the floor while its Spearman is the highest of any model (0.282 against 0.265 and 0.248). Reporting only the correlation would make it the best model; reporting only the error would make it worse than useless. **Neither reading is dishonest on its own, which is the argument for printing both.**

That particular ranking advantage does **not** survive testing — no ranking comparison on `protein_cluster` is resolved (§9) — but the divergence does not depend on it: the RMSE and Spearman results point in opposite directions regardless of which model ranks best.

**Isotonic recalibration confirms the diagnosis.** Fitting a monotone map from prediction to label on validation data alone moves the neural network from 1.370 to 1.223 on `protein_cluster`, from worse than the floor to 0.919 of it, without retraining anything. The ordering carried signal the magnitudes did not.

---

## 7. Ablation: does gating on similarity help?

The combined model was designed to switch between its parents by similarity — trust the neighbour when the test pair resembles training data, the network when it does not. **It does not work.**

| Split | constant blend | best similarity gate | gain from gating |
| --- | ---: | ---: | ---: |
| `random` | 0.868 | 0.870 | -0.001 |
| `new_drug` | 0.997 | 0.999 | -0.001 |
| `scaffold` | 1.034 | 1.048 | -0.013 |
| `new_protein` | 1.214 | 1.248 | -0.034 |
| `protein_cluster` | 1.228 | 1.230 | -0.003 |
| `both_new` | 1.324 | 1.316 | +0.008 |

Gating gains between -0.034 and +0.008 pK<sub>d</sub> and is negative on 5 of six splits. A constant weight, which ignores similarity entirely, does as well or better almost everywhere.

**The constant blend was built as a control before the experiment was run, and it changed the conclusion.** Averaging two imperfect predictors reduces variance on its own; that is free and has nothing to do with similarity. Without the control, "the similarity-weighted model beats both parents" would have been true, publishable, and wrong about its own cause.

---

## 8. Error analysis

![Median nearest-pair similarity and extreme-label share among the ten worst predictions](docs/assets/m6_error_patterns.png)

The ten worst-predicted test pairs per split, scored with the combined model averaged over its seeds. Every share is reported against its base rate in the rest of that split, because a share without a base rate is not evidence.

### 8.1 The failures are the extreme affinities, not the unfamiliar pairs

| Split | top-decile labels among worst 10 | base rate | enrichment |
| --- | ---: | ---: | ---: |
| `random` | 40% | 10.0% | 4.0× |
| `new_drug` | 50% | 10.0% | 5.0× |
| `scaffold` | 40% | 10.0% | 4.0× |
| `new_protein` | 60% | 9.9% | 6.0× |
| `protein_cluster` | 90% | 10.1% | 8.9× |
| `both_new` | 70% | 9.4% | 7.4× |

Extreme labels dominate the failures on every split. On `protein_cluster`, 90% of the ten worst pairs sit in the top decile of affinity against a 10.1% base rate, an enrichment of 8.9×, and 9 of the ten are **under**-predictions (mean signed error -3.76 pK<sub>d</sub>).

**Low similarity is a weaker signal than it first appears.** It is enriched among the failures on the random split (median 0.283 against 0.674) but barely on the grouped splits, where low similarity is simply the norm — on `protein_cluster` it is 0.064 against 0.132. A variable that describes nearly every pair cannot discriminate between them.

### 8.2 Interpretations, offered as hypotheses

**None of the following is tested, and none should be read as a finding of this project.**

1. *Regression to the mean under uncertainty.* With no homologous protein available, the model has little to condition on and predicts near the training average, which is wrong by the largest margin precisely for the strongest binders. The signed errors are consistent with this; nothing here establishes it.
2. *Potent binders are mechanistically distinctive.* Very tight binding often involves specific structural complementarity that a mean-pooled sequence embedding and a topological fingerprint cannot represent. This is a plausible reading, not a demonstrated one, and testing it would require structural work the brief excludes.
3. *Label noise concentrates in the tails.* Extreme affinities are harder to measure, and the strongest may carry the largest experimental uncertainty. The cleaned table collapses repeated measurements to a median but does not model their spread, so this cannot be separated from genuine model error here.

**Comment is invited on all three.** Distinguishing them would need measurement uncertainties the cleaned dataset does not retain.

---

## 9. Methodological incidents

Defects found during the work, kept because the corrections are part of the result.

**A silent similarity bug.** The similarity baseline computed protein similarity from a hash of the sequence rather than the sequence. Every protein pair scored zero, every prediction silently fell back to the mean, and the model still produced plausible numbers. A unit test asserting that an exact repeat of a training pair recovers its label caught it.

**A wrong claim about the baseline.** An early note asserted that a constant predictor at pK<sub>d</sub> 5.0 would beat an honest model on RMSE. Measured: the training mean gives 1.302 and the constant 1.517. The mean minimises squared error by construction; the claim confused the mode of the distribution with its mean.

**Two overclaims from one habit.** A ranking advantage of 0.017 was reported as "the best Spearman" with no interval computed. Bootstrapping removed it. The one comparison that survived, at +0.034 with a bound 0.002 from zero, was then found to flip when only the bootstrap's RNG seed changed — eight seeds excluded zero and a ninth did not. Both corrections stand in the project log beside the claims they replace, and the nine-seed agreement rule (§5) exists because of the second.

**A conflation of two different problems.** Seed agreement was briefly described as addressing multiplicity. It does not: all nine seeds resample the same test set, so agreement measures whether the computation reproduces, not whether the effect is real.

**An invariant stated too strongly.** Isotonic recalibration was documented as unable to change Spearman. Its own test failed, 0.9821 → 0.9846: isotonic regression is non-decreasing rather than strictly increasing, and its flat segments create ties that move the statistic. It cannot *reverse* an order, which is all the argument needs.

**A mixed-encoding file.** Writing the project log with Python's default encoding on a cp1252 machine put raw Windows-1252 bytes into a UTF-8 file. Repaired byte by byte, with an explicit encoding rule added to the project's instructions.

**A cross-session commit.** Two agent sessions shared one working tree. One staged the project log by explicit path, as the rules require, and carried the other's uncommitted edit to that same file into its commit. Naming a path prevents sweeping in other *files*; it does nothing about another writer's edits to the file named. Neither commit was rewritten.

---

## 10. Limitations

- **One split seed.** Every split is built with a single fixed seed. The neural network is run with five model seeds per split, so training noise is quantified; split-to-split variation is not.
- **The neural network is lightly tuned.** Four configurations, chosen on one split's validation set and frozen. No split has its best settings, by design.
- **The smallest ESM-2**, mean-pooled, which discards where in the sequence anything happens — and a binding site is a location. **12.1% of sequences exceed the 1,022-residue limit** and were truncated (171 sequences, a median of 274 residues discarded and at most 3,106).
- **Censored measurements were dropped**, not modelled.
- **322 pairs at pK<sub>d</sub> 4.0 and 6 above pK<sub>d</sub> 12 were kept** and verified against nothing.
- **The hardest split has the tightest floor.** `protein_cluster` has the lowest label spread of any test set, so a relative score there is measured against a harder bar; the absolute errors confirm the effect is real but smaller than the relative column suggests.
- **No structural or docking work**, by design.
- **No novelty.** Every method here is published; the contribution is the measurement protocol, not the models.

---

## 11. Reproduction

Python 3.12. PyTorch is installed from its own CPU index and PyTDC with `--no-deps`; `docs/setup.md` explains both.

```bash
python -m venv .venv
.venv/Scripts/activate            # source .venv/bin/activate on POSIX
pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install --no-deps PyTDC==1.1.15

python scripts/download_data.py      # ~1 min
python scripts/prepare_data.py       # ~1 min
python scripts/compute_stats.py
python scripts/run_baselines.py      # ~3 min
python scripts/embed_proteins.py     # ~8 min, downloads ESM-2 weights
python scripts/run_mlp.py            # ~21 min
python scripts/compare_rankings.py   # ~11 min
python scripts/run_combined.py       # ~2 min
python scripts/analyse_errors.py     # ~2 min
python scripts/make_results.py
python scripts/make_readme.py        # regenerates this file
```

Tests: `python -m pytest -m "not slow"`. The `slow` marker covers tests that shell out to MMseqs2.

**Every current result in this README is read from a saved result file** by `scripts/make_readme.py`; none is typed by hand. The exception is §9, which quotes figures from states the project has since moved past — a claim that was withdrawn, an interval that no longer stands. Those cannot come from a current result file by definition, and they are transcribed from `docs/PROJECT_LOG.md`, which records each with the measurement that produced it.

---

## 12. Repository layout

```
dpb/                 library code
  prepare.py         cleaning decisions
  splits.py          the six splits
  scaffolds.py       Bemis-Murcko grouping
  protein_clusters.py  MMseqs2 clustering and its fallback
  similarity.py      fingerprints, Tanimoto, k-mer cosine
  baselines.py       the three baselines
  features.py        ESM-2 embeddings
  mlp.py             the neural network
  combined.py        blending and recalibration
  metrics.py         metrics and bootstrap machinery
scripts/             one script per pipeline stage
tests/               unit tests
docs/
  PROJECT_LOG.md     every decision, defect and correction, dated
  milestones.md      the plan and its status
  splits.md          split methodology
  setup.md           environment notes
  assets/            generated tables, charts and result files
```

`docs/PROJECT_LOG.md` is the primary record. It contains the reasoning behind every decision, the defects found, and the hypotheses that were disproved.

---

## 13. Conclusions

1. **The split dominates the score.** The same combined model cuts 43% of the floor's error under a random split and 11% when no homologous protein is available. A result reported under only the first is not wrong, but it is not an estimate of generalisation either.
2. **Protein generalisation is the hard part, not drug generalisation.** Holding out whole protein families costs far more than holding out whole chemical scaffolds.
3. **The protein language model did not pay for itself here.** It loses to a similarity baseline on every split under these constraints — which are real constraints, not a verdict on the approach.
4. **Blending beat both parents; the clever gating did not.** The control built to tell those apart is the only reason the difference is known.
5. **Error and ranking can disagree completely.** The same five runs support "best model" or "worse than useless" depending on which metric is printed.

---

## 14. What I learned

<!-- PLACEHOLDER — to be written by the author. -->

> *This section is deliberately left for the repository's author to write.*

