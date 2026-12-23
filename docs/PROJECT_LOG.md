# Project log

A running record of what was done, in order, and **why** each choice was made.
Decisions are written down here when they are made rather than reconstructed
afterwards.

This is the raw material the final README is distilled from — not its draft.
The README is a findings report: motivation, data, method, results,
limitations, reproduction. It carries the decisions and the numbers from this
log, stated as conclusions, with no tutorial content.

Format per entry: what was done, why, what it produced, and anything that
should be stated as a limitation.

**Numbers in this log are measured, never estimated.** Anything unverified is
labelled a hypothesis. Anything not yet done says so.

---

## M0 — Environment and data availability

**Date:** 2026-12-22 · **Status:** environment done; data downloaded late in the
day after an outage; statistics and pKd conversion still outstanding.

**What was done**

- Cloned `Ibrahimango02/drug-protein-binding` into `C:\Dev\drug-protein-binding`.
- Created a Python **3.12** virtual environment, installed the CPU-only PyTorch
  wheel, RDKit, PyTDC and the scientific stack. Versions pinned in
  `requirements.txt`, rationale in `docs/setup.md`.
- Wrote `scripts/download_data.py`, which **validates its own output** before
  reporting success.
- Confirmed RDKit and PyTorch both import and execute real operations before
  any modelling code was written.

**Why these choices**

| Choice | Reason |
| --- | --- |
| Python 3.12, not 3.13 | PyTDC 1.1.15 requires `numpy>=1.26.4,<2.0.0`. numpy 1.26.4 publishes no cp313 wheel, so pip tried to compile it from source and there is no C compiler on this machine. On 3.12 the wheel exists. |
| PyTDC installed with `--no-deps` | PyTDC 1.1.15 hard-pins `cellxgene-census==1.15.0`, a single-cell genomics package whose every release caps at `python <3.12`, and `tiledbsoma`, a C++ package with no Windows wheel. Neither is related to drug-target data. Installed normally, pip backtracks through older PyTDC releases and reports confusing errors about `scikit-learn` and `numpy` that are in fact already satisfied. |
| Rejected a Python 3.11 environment | The full dependency set does resolve there, but pulls roughly 2 GB of `transformers`, `datasets`, `accelerate` and `tiledbsoma` that this project never calls. |
| Current RDKit despite PyTDC's `rdkit<2024.3.1` pin | We call RDKit directly for fingerprints and scaffolds and never use TDC's RDKit helpers. pip prints a dependency warning, which is expected. |
| Download script validates its own output | **TDC does not check HTTP responses.** See the outage entry below. |

**Environment produced**

```
Python 3.12
PyTDC 1.1.15
torch 2.16.0+cpu
rdkit 2026.9.3
numpy 1.26.4 · pandas 2.2.3 · scikit-learn 1.5.2 · scipy 1.13.1
matplotlib 3.9.2 · pytest 8.3.3
mmseqs2 15-6f452+ds-2 (via WSL Ubuntu-24.04)
```

### The Harvard Dataverse outage

TDC routes every dataset download through `dataverse.harvard.edu/api/access/datafile/`.
Its code contains **no alternative host**, and `tdcommons` publishes no Hugging
Face mirror, so there was no provenance-preserving fallback. The project was
blocked for most of the day.

The first attempt *looked* successful: a progress bar reached 100% and TDC
reported success. What it had actually saved was a **132-byte HTML
`504 Gateway Time-out` page**, written to `data/bindingdb_kd.tab` as if it were
the dataset. Had statistics been computed at that point, they would have
described a web server's error message.

Over several hours the endpoint returned 504, then 404, then 502, then briefly
recovered, then 503 — a backend flapping rather than cleanly down. The file was
retrieved during one of those windows.

`scripts/download_data.py` now refuses the failure mode: it rejects a payload
beginning with `<`, enforces a 1 MB floor, and requires the expected columns.

**Limitation to state plainly**

Reproducing this project depends on a third-party API that was unreliable for
at least one full day. Anyone re-running it may be blocked through no fault of
the code. The validating download script turns a silent corruption into a loud
failure, which is the most the repo can do about it.

---

## M0 data audit — what the real file contains

**Date:** 2026-12-22

The dataset was examined before any conversion or cleaning. Every figure below
was measured directly from `data/bindingdb_kd.tab` (54,432,102 bytes) and
independently reproduced in a second session.

**Raw contents**

```
rows                           : 66,434
unique drug IDs (ID1)          : 10,636
unique protein IDs (ID2)       :  1,090
unique protein sequences (X2)  :  1,413
unique (ID1, ID2) pairs        : 44,054
missing Y                      :      0
Y range                        : 0.0 .. 10,000,000.0  (raw Kd in nM)
sequence length min/median/max : 53 / 629 / 4,128
```

Columns are TDC's generic multi-prediction headers, **not** the friendly names
used by its `DTI` class: `ID1`=drug ID, `X1`=SMILES, `ID2`=protein ID,
`X2`=sequence, `Y`=label.

Matrix sparsity: 10,636 × 1,090 = 11.6M possible pairs, 44,054 measured —
**0.4% filled**.

**Five problems found**

| # | Finding | Measured |
| --- | --- | --- |
| 1 | Byte-identical duplicate rows | ~14,160 (`drop_duplicates()` → 52,274 rows) |
| 2 | Pairs measured more than once | 11,917, of which **3,174 disagree** on Y; worst disagreement 5.5e6-fold, median ratio 1.0 |
| 3 | Physically impossible `Kd = 0` | 2 rows, both protein `P34971` |
| 4 | Assay-ceiling values | **33 rows** at exactly 1e7 nM (10 mM); none above it |
| 5 | **Rows with no protein ID** | 4,938 (7.4%); `ID2` is NaN while `X2` is present — 325 distinct sequences with no UniProt ID and **zero overlap** with sequences that have one |

**On TDC's reported row count.** TDC's `name2stats['bindingdb_kd']` is 52,284.
This is **not** pair-level dedup (44,054) and not the raw count (66,434); it
matches *exact-row* dedup at 52,274, ten rows apart — a dataset version
difference rather than a discrepancy. An earlier hypothesis that it counted
deduplicated pairs was tested and **disproved**.

### Label units, confirmed from source rather than assumed

The brief required checking the units in TDC's documentation. The authoritative
answer is TDC's own conversion code, `tdc/utils/label.py`:

```python
convert_y_unit(y, 'nM', 'p')  ->  -np.log10(y * 1e-9 + 1e-10)
```

So the source unit is **nM**, confirmed in the conversion path itself.

**The `+1e-10` pseudocount is a problem, and it is silent.** It was presumably
added to stop `log10(0)` from failing, but it distorts every tight-binding
value, not only zeros:

| True Kd | Correct pKd | TDC returns |
| --- | --- | --- |
| 1 nM | 9.0000 | 8.9586 |
| 0.1 nM | 10.0000 | 9.6990 |
| 0 | undefined | 10.0000 |

Measured on this file: pKd is **hard-capped at exactly 10.0**, **4,682 rows
(7.05%)** are shifted by more than 0.01, and 785 by more than 0.1. (Counting
only rows where the undistorted formula is finite, i.e. excluding the 2 zeros,
those figures are 4,680 and 783 — both conventions are correct, and the
difference is exactly those two rows.) The entire
high-affinity tail is compressed toward the ceiling, with a pile-up at exactly
10. Nothing about the output column looks wrong.

---

## M1 — Splits and leakage tests

**Date:** 2026-12-22 · **Commits:** `b67943d`, `e339eef` · **Status:** committed
and pushed; one known bug, see below.

**What was done**

- `dpb/splits.py` — six split types: `random`, `new_drug`, `new_protein`,
  `both_new`, `scaffold`, `protein_cluster`.
- `dpb/scaffolds.py` — Bemis-Murcko scaffolds via RDKit.
- `dpb/protein_clusters.py` — MMseqs2 clustering, with a 3-mer Jaccard
  approximation as fallback.
- `tests/test_splits.py`, `tests/test_grouping.py` — **73 tests**.
- Full detail in `docs/splits.md`.

**Why these choices**

| Choice | Reason |
| --- | --- |
| One `grouped_split` routine for four of the six splits | `new_drug` and `new_protein` are the special case of `scaffold` and `protein_cluster` where each entity is its own group. Less code to trust. |
| Groups balanced by **pair** count, not group count | Groups differ enormously in size — one protein may carry thousands of measurements and another three — so splitting on the number of groups gives wildly unbalanced pair counts. |
| Leakage tests run on a **synthetic fixture**, not BindingDB | A test needing a 50,000-row download is slow, breaks when a server is down, and cannot distinguish a broken splitter from changed data. The fixture's true grouping is known in advance (24 drugs in 8 scaffold families, 18 proteins in 6 sequence families), so a passing test is evidence the splitter groups *correctly*, not merely that it ran. It also meant M1 proceeded while the download was blocked. |
| A positive control asserting the random split **does** leak | If the leakage checks ever report the random split as clean, they cannot detect leakage and no other result should be believed. |
| MMseqs2 installed via WSL, approximation kept as fallback | MMseqs2 ships no Windows build. `cluster_proteins(method="auto")` prefers it and falls back; `method="mmseqs"` raises rather than silently downgrading. The repo never hard-requires WSL. |
| MMseqs2 from Ubuntu's apt package, not a downloaded binary | Safer provenance than fetching and executing a release artifact. |

**Found by failing tests, not by inspection**

- The splitter **silently returned an empty validation set** when groups were
  too few to fill three buckets (four scaffolds gave train 3 / test 1 /
  valid 0). This would have disabled M3 tuning without any error. It now raises.
- Python's `write_text` translated newlines to CRLF on Windows, so MMseqs2 read
  every FASTA header as `s0\r` and echoed the carriage return into its cluster
  table, which `splitlines()` then split on. Protein IDs now enter the FASTA as
  surrogate names, so no real ID can break parsing by containing whitespace or
  a pipe — real UniProt IDs such as `sp|P00533|EGFR_HUMAN` contain both.

**Retention on the synthetic fixture** (fixture numbers, not results)

```
split                train   valid    test  dropped    kept
random                 302      43      87        0   100%
new_drug               306      36      90        0   100%
new_protein            288      48      96        0   100%
both_new               204       4      20      204    53%
scaffold               270      54     108        0   100%
protein_cluster        288      72      72        0   100%
```

**Hypothesis, not yet tested:** `both_new` will retain far less than 53% on the
real dataset, because the real drug × protein matrix is 0.4% filled rather than
fully crossed, making it much less likely that a measured pair has both its
drug and its protein in the same bucket.

**Limitations recorded**

- **Known bug, in pushed code.** The splits key proteins on `Target_ID`. 7.4% of
  real rows have no `Target_ID`, and pandas `groupby` discards NaN keys
  silently. Worse, two sequences carry two IDs each, so keying on ID splits one
  protein into two — which can place the same protein in training and test.
  That is leakage, in the code written to prevent leakage. Fix agreed below.
  The existing partition tests would have caught it had the fixture contained a
  row with a missing ID; that is a gap in the fixture, not in the tests.
- MMseqs2 and the 3-mer approximation both recover the synthetic fixture's six
  families exactly, but that fixture contains no indels and no remote
  homologs — precisely the cases where the two methods diverge. This is
  evidence the code works, **not** evidence the methods agree on real
  sequences. A comparison on real data is planned and has not been run.
- The 10 MMseqs2 tests shell out to WSL and dominate runtime (~90 s for the
  full suite, ~5 s with `-m "not slow"`).

---

## M0 cleaning decisions — agreed, implementation pending

**Date:** 2026-12-22 · **Status:** decided and approved; **not yet implemented**.

Five decisions the brief requires to be documented. All were surfaced to the
project owner and approved; none has been written into code yet.

| # | Decision | Reason |
| --- | --- | --- |
| 1 | **Drop byte-identical duplicate rows** | They are literally the same row; no information is lost. The only decision here with no trade-off. |
| 2 | **Collapse conflicting duplicate pairs by median pKd**, and report how many disagreed by more than 10-fold | Median, not mean, because a single 5.5e6-fold outlier drags a mean anywhere. In pKd rather than raw nM, because affinities span a billion-fold range and averaging raw values lets the largest dominate; averaging in log space treats "10× tighter" consistently. TDC's own `harmonize_affinities(mode='mean')` averages raw nM and is therefore not used. |
| 3 | **Drop the 2 `Kd = 0` rows** | Physically impossible — infinitely tight binding. A data-entry artifact that TDC's formula silently converts into the dataset's two strongest binders. |
| 4 | **Drop the 33 assay-ceiling rows** (`Y >= 1e7`) | 10 mM reads as "no binding detected", i.e. right-censored: the truth is "weaker than 10 mM", not "exactly 10 mM". Feeding it as a precise value teaches a number nobody measured. 0.05% of rows, so the cost is negligible. |
| 5 | **Identify proteins by sequence, not `Target_ID`** | Every row has a sequence; 7.4% lack an ID. The sequence is what the model actually sees, since ESM-2 embeds sequences, not accession numbers. Same sequence must mean same protein, or leakage prevention does not hold. The original ID is kept alongside for reporting. |

**Order of operations**, which matters:

1. Drop exact duplicate rows
2. Drop the 2 zero-Kd rows
3. Drop the 33 ceiling rows
4. Convert to pKd with **`pKd = -log10(Kd * 1e-9)`**, computed directly
5. Collapse remaining duplicate pairs by median pKd
6. Build the protein key from the sequence

Step 4 comes after steps 2 and 3 deliberately: with the impossible and censored
values already removed, no pseudocount guard is needed, so TDC's `+1e-10` and
its 7% distortion and hard cap at pKd 10.0 are avoided entirely. The formula is
stated plainly here as the brief requires.

**To be stated as a limitation:** steps 1-4 are clear-cut; step 2's
median-versus-mean choice and the 10-fold reporting threshold are judgement
calls that a reasonable person could make differently, and step 5 changes what
"a protein" means across the whole project.

### Expected effect of the pipeline

Reproduced independently in a second session and re-checked here:

```
raw rows ................................... 66,434
after exact-row dedup ...................... 52,274
after dropping 2 zeros and 33 ceiling rows . 52,239
unique pairs keyed on (sequence, SMILES) ... 46,083
```

Of those pairs, 3,487 have more than one row and **1,568 disagree by more than
1 log unit**. That is far larger than the 3,174 figure measured on raw `(ID1,
ID2)` pairs, because keying on sequence merges rows that `Target_ID` had kept
apart. **The 1,568 is the number to state as the limitation**; the smaller one
understates the problem.

### Correction: the ceiling count was wrong in the first version of this log

First logged as "70 rows at or above 5.9e6 nM". **The ceiling is 33 rows at
exactly 1e7 nM.** 70 is the count at `Y >= 5.9e6`, a threshold used for an
exploratory check and then mistakenly reported as though it were the ceiling
rule itself. Caught by the second session, which could not reproduce 70 at any
threshold it tried, and confirmed here. The decision was always "drop the assay
ceiling"; only the count attached to it was wrong.

Recorded rather than quietly edited, because a number that moved is exactly the
kind of thing this log exists to keep honest.

### Decision 6 — implausibly tight values, OPEN

**Status:** raised by the second session, **not decided, not implemented.**

The approved rules guard the weak-binding end and leave the tight end open.
After steps 1-4 the label runs **pKd 2.0 to 15.0**. pKd 15 is Kd = 1 femtomolar.
Measured here (strictly greater than):

```
rows above pKd 12 : 12      (second session reports 13 using >=)
rows above pKd 13 :  7      (reports 8)
rows above pKd 14 :  3      (reports 4)
smallest raw Y    : 1e-06, 1e-05, 3e-05, 0.000214, 0.00025, 0.00041 nM
```

**Hypothesis, explicitly not a fact:** these look like unit errors or
placeholders in the source rather than real measurements. The tightest
well-characterised natural complexes sit near pKd 14, so pKd 15 is outside the
range of what is normally measurable. **This has not been checked against
BindingDB** and no row has been inspected individually.

The symmetry argument is the strongest point in favour of acting: if 10 mM is
dropped because it reads as a sentinel rather than a measurement, the same logic
applies at the other end. The argument against is that these are real rows and
dropping them on a hunch is exactly the kind of silent data surgery this project
is meant to avoid.

Owner's decision. Until it is made, the pipeline keeps all 13.

---

## M0 cleaning pipeline — implemented

**Date:** 2026-12-22 · **Status:** implemented and committed. **M0 statistics
are done, and they surfaced a blocker for M2 — see the final section below.**

Approved by the owner on a voice call, confirmed in writing in this session's
chat before any code was written. (An earlier relay of that approval arrived
from the other session; it was refused as authorisation, correctly — approval
does not travel between sessions. Logged because the refusal cost one message
and is the behaviour to repeat.)

**What was done**

- `dpb/prepare.py` — the six decisions as library code, each documented at the
  point it is applied, with the reasoning inline rather than only here.
- `scripts/prepare_data.py` — CLI. Prints before/after row counts for every
  step so the cleaning is auditable from the terminal; writes
  `data/bindingdb_kd_clean.tsv` and `results/cleaning_report.json`.
- `scripts/compute_stats.py` — writes `results/dataset_stats.json` and
  `figures/label_distribution.png`. **No statistic is typed by hand anywhere**;
  the README will read the JSON.
- `tests/test_prepare.py` — 15 tests, one per decision, on a fixture that
  contains one instance of every problem the real file has. Remove any single
  cleaning step and at least one test fails.

**Why these choices**

| Choice | Reason |
| --- | --- |
| Label column named `pKd`, and **no column named `Y`** | Raw `Y` is nanomolar; the cleaned label is a negative log. Reusing the name would let any downstream code read one as the other and get a plausible-looking wrong answer. Code that still expects `Y` now raises a `KeyError` instead of failing silently. `dpb/splits.py` has `LABEL = "Y"` and will need pointing at `pKd`; that file belongs to the other session. |
| `Protein_Key` is a SHA-1 prefix of the uppercased sequence | Short, stable across runs, and obviously not a UniProt accession, so it cannot be mistaken for one. `Target_ID` is carried alongside for reporting only. |
| `kd_nm_to_pkd` raises on a non-positive Kd rather than guarding | The guard is what TDC does, and its pseudocount is the distortion decision 4 exists to avoid. Refusing the input forces the caller to drop those rows deliberately. |
| `--high-pkd` defaults to `keep` | Decision 6 is still open. The default must not quietly implement one of the options. |

**What it produced** — measured by `python scripts/prepare_data.py`:

```
step                          before     after   removed
raw                           66,434    66,434         0
drop_identical_rows           66,434    52,274    14,160
drop_non_positive_kd          52,274    52,272         2
drop_assay_ceiling            52,272    52,239        33
collapse_duplicate_pairs      52,239    46,083     6,156
high_pkd                      46,083    46,083         0   (kept, undecided)
```

All four predicted counts (66,434 → 52,274 → 52,239 → 46,083) reproduced
exactly. Post-cleaning statistics, from `results/dataset_stats.json`:

```
pairs ........................ 46,083
unique drugs ................. 10,636
unique proteins (sequence) ... 1,412
unique Target_IDs ............ 1,088
matrix density ............... 0.307% of 15,018,032 possible pairs
pKd mean / std ............... 5.779 / 1.302
pKd min / max ................ 2.000 / 14.000
measurements per drug ........ median 1, max 398
measurements per protein ..... median 7, max 532
sequence length .............. 53 / 578 / 4,128  (min/median/max)
pairs with repeat measurements 3,487, worst disagreement 8.50 log units
```

**Two predictions did not survive contact with the data.** Both were mine and
both were wrong in the same direction — the median collapse absorbs extremes:

- Expected 13 pairs above pKd 12; the actual count is **6**, and the maximum is
  **14.000**, not 15.000. The 13 was measured on rows *before* pair collapse,
  so where an implausible measurement shared a pair with ordinary ones the
  median discarded it. Decision 6 therefore concerns 6 pairs, not 13.
- Expected 1,413 unique sequences; **1,412** survive, one having existed only
  in rows that cleaning removed.

**Limitations**

- 1,568 pairs disagree by more than 1 log unit and are represented by a single
  median value that hides that spread. `n_measurements` is kept per pair so a
  later step can weight or exclude them.
- Median-versus-mean and the 1-log reporting threshold are judgement calls.
- Decision 6 remains open; all 6 pairs above pKd 12 are kept.
- The 10 µM problem below is **not** addressed by this pipeline.

### The 10 µM spike — a blocker for M2, nobody's decision yet

Found while reading the label distribution this pipeline produced, not predicted
by anyone beforehand.

```
pairs at exactly pKd 5.000 ... 20,860 of 46,083  (45.27%)
raw rows at exactly 10,000 nM  32,204 of 66,434  (48.47%)
```

pKd 5.0 is Kd = 10,000 nM = **10 µM**, a standard screening cut-off. Nearly half
the dataset sits on that single value, which is why the 25th percentile and the
median of pKd are both exactly 5.000.

**Hypothesis, clearly labelled as one:** these are left-censored results — "no
measurable binding at the highest concentration tested" recorded as though the
Kd were exactly 10 µM. **Not verified.** It has not been checked against
BindingDB's own conventions, and no individual record has been inspected.

Why it blocks M2 rather than being a curiosity — **the first version of this
entry gave the wrong reason; see the correction below.** The spike distorts M4
in three measurable ways:

- **The metrics measure the wrong skill.** Half the benchmark is a single
  censored value, so a model is largely rewarded for telling "10 µM screening
  negative" apart from "real measurement" — a near-binary task — rather than for
  predicting affinity, which is what this project claims to compare.
- **Headline RMSE is flattered.** On the 25,223 pairs *not* at 5.0, mean/std is
  6.423/1.477 and the best possible constant scores RMSE 1.4769, against 1.3021
  across the whole set. The mass at 5.0 makes every model look better than it is
  on genuine measurements.
- **Rank metrics are capped.** Spearman is undefined for a constant predictor,
  and a 45% tie group limits the attainable correlation — which hits M4's
  Spearman and Pearson columns directly.

#### Correction: "a constant 5.0 baseline would beat honest models" was wrong

First logged as: a baseline predicting 5.0 everywhere would be exactly right on
45% of the test set and would therefore beat honest models on RMSE. **That does
not follow, and the numbers disprove it.** Measured on the cleaned table:

```
RMSE predicting the mean (5.779) ... 1.3021
RMSE predicting 5.0 everywhere ..... 1.5173
```

Predicting 5.0 is *worse*, and necessarily so: the mean minimises squared error
by construction, so no other constant can beat it there. The error was reasoning
from "right on 45% of rows" straight to "wins on a squared-error metric" without
checking — the mode and the mean are not the same number here, and only the mean
is optimal for RMSE. Raised by the other session and reproduced here exactly,
including 1.4769 on the non-5.0 subset.

The blocker stands; only the mechanism changed. Recorded rather than edited
away, because reasoning that looked obvious and was wrong is the most useful
kind of entry this log holds.

**Nothing has been done about it.** The options are the owner's: keep as-is and
state it loudly, drop the censored rows, treat them as a separate class, or
model them as censored. This entry exists so the finding cannot be lost, per the
rule that silent failures and disproved expectations are what this log is for.

---

## M1 follow-up — protein identity bug fixed, real split numbers, clustering compared

**Date:** 2026-12-22 · **Status:** done. 91 tests pass.

**What was done**

- `dpb/splits.py` now groups proteins on `Protein_Key` (hash of the uppercased
  sequence, supplied by `scripts/prepare_data.py`), not `Target_ID`. `TARGET_ID`
  remains defined for reporting with an explicit "never group on this" comment.
- `LABEL` changed from `Y` to `pKd`. The two names are deliberately distinct:
  raw `Y` is nanomolar and `pKd` is a negative log, so a shared name would let
  code read one as the other and return a plausible wrong answer.
- Added `_require_no_missing_keys`: splitting now **raises** when the grouping
  column contains any missing value, instead of letting pandas `groupby` drop
  those rows silently.
- The synthetic fixture now gives every third protein **no `Target_ID`**,
  mirroring the 7.4% of real rows that carry a sequence but no accession.
- Ran the splits on the real cleaned table for the first time.

**Why these choices**

| Choice | Reason |
| --- | --- |
| Raise on a missing grouping key rather than drop or impute | The original failure was silent. A loud failure at split time is recoverable; rows vanishing from every bucket at once is not detectable downstream. |
| Put the missing-ID case in the fixture | This was the gap that let the bug reach `main`. The existing partition tests caught it the moment the fixture contained such a row - seven tests failed immediately, including pair keys colliding because `None` is not a unique identifier. |
| Keep `TARGET_ID` defined rather than delete it | It is still wanted for reporting and for joining back to UniProt. Deleting it would invite someone to re-derive it and group on it again. |

**Real per-split retention** — the M1 deliverable that was blocked until the
data arrived. Seed 20251222, 46,083 cleaned pairs, 5,090 scaffolds, 692 protein
clusters:

```
split                train   valid    test  dropped    kept
random               32258    4608    9217        0   100%
new_drug             32445    4429    9209        0   100%
new_protein          32261    4607    9215        0   100%
both_new             22670     439    1867    21107    54%
scaffold             32187    4751    9145        0   100%
protein_cluster      32916    4347    8820        0   100%
```

### Disproved prediction: both_new retention did NOT collapse

The M1 entry predicted that `both_new` would "retain far less than 53% on the
real dataset, because the real matrix is 0.4% filled rather than fully crossed."

**Wrong.** Real retention is **54%**, statistically indistinguishable from the
fixture's 53%.

**Hypothesis for why, not verified:** the real matrix is sparse but extremely
*lumpy* - a small number of proteins carry a large share of all measurements. A
pair is likely to involve one of those heavily-measured proteins, so bucket
agreement is far more probable than uniform sparsity would imply. Sparsity alone
was the wrong mental model.

Recorded because a prediction that failed is worth more than one that happened
to hold. The `both_new` validation set is small in absolute terms (439 pairs),
which is the number that actually constrains tuning there.

### MMseqs2 vs the 3-mer approximation, on real sequences

Previously listed as planned and not run. Run now, on all 1,412 cleaned
sequences:

```
MMseqs2 clusters        : 692
3-mer approx clusters   : 1,086
groups identical        : 484 of MMseqs2's 692
protein-cluster test set: 8,820 (MMseqs2) vs 9,180 (3-mer)
```

On a 400-protein sample (79,800 pairs), the two methods agree on 99.72% of
pairwise "same cluster?" questions - but that figure is misleading, because
almost all protein pairs are unrelated and trivially agree. The informative
number: **of the 319 sampled pairs MMseqs2 groups together, the approximation
groups only 98.** It misses roughly 69% of the relationships MMseqs2 finds.

This is direct evidence for the direction stated when the approximation was
written: it clusters too loosely, leaves related proteins in separate clusters,
and so leaves leakage in place that flatters "new protein" results. Installing
MMseqs2 was worth it, and that is now measured rather than assumed.

**Limitation:** MMseqs2's own output is itself a function of `--min-seq-id 0.3`
and `-c 0.8`. Those are conventional choices, not calibrated for this dataset,
and no sensitivity analysis over them has been done.

---

### Process note: a commit corrupted this file's encoding

Commit `a62f4fd` wrote three Windows-1252 bytes into this log - 0x97 (em dash)
twice and 0xB7 (middot) once - leaving the rest UTF-8 and the file in mixed
encoding. It stopped being valid text and editing tools refused it. Caught by
the second session and repaired in `6fd55a5`; 0 replacement characters, so
nothing was lost.

Cause, confirmed rather than guessed: Python's `pathlib.write_text()` uses the
*locale* encoding, which is `cp1252` here, not UTF-8. Reproduced directly -
`write_text("em dash \u2014")` emits `b"\x97"`, while passing
`encoding="utf-8"` emits the correct `b"\xe2\x80\x94"`.

A rule was added to `CLAUDE.md` because this will recur otherwise: the same trap
applies to `read_text()`, and to PowerShell's `Set-Content` and `Out-File`.
Reading a UTF-8 file with the locale default is the more dangerous direction,
since it corrupts content that was already correct.

An audit of all 21 tracked files after the repair found every one decoding as
UTF-8, with no replacement characters and no mojibake.

---

## Decision 7 — drop the 10 µM censored rows

**Date:** 2026-12-22 · **Status:** decided by the owner, implemented, committed.
**This unblocks M2.**

The owner chose to **drop** the rows sitting on the 10 µM screening cut-off,
after being shown all four options (keep and state it, drop, treat as a separate
class, model as censored) with the cost of each.

| Choice | Reason |
| --- | --- |
| **Drop** rows at exactly `Kd = 10,000 nM` | The benchmark's stated purpose is to measure how much worse affinity prediction gets on unseen drugs and proteins. That comparison is only interpretable if every label means the same kind of thing. Mixing "measured 10 µM" with "no binding detected at 10 µM" means the metrics partly score a near-binary screening-negative detector instead. |
| Applied **before** pairs are collapsed, not after | A pair holding one censored reading and one genuine one keeps the genuine value. Collapsing first would hand that pair a median pulled toward the cut-off — a number nobody measured. Proved by `test_decision_7_genuine_reading_survives_a_censored_sibling`. |
| Matched on **exact equality** to 10,000 nM, not a range | The sentinel is the exact cut-off value. A range would also discard genuinely measured affinities that happen to land near 10 µM. |
| Kept runnable via `--censored keep` | The censoring claim is a **hypothesis that has not been verified** against BindingDB. Both datasets must stay reproducible so the decision can be revisited without rewriting code. |
| Rejected: treat as a separate class (option 3) | The more faithful treatment, and the better science, but it roughly doubles M2–M4 and changes the project's shape. Recorded here as the alternative a reasonable person would pick. |

**What it produced** — `python scripts/prepare_data.py`:

```
step                          before     after   removed
raw                           66,434    66,434         0
drop_identical_rows           66,434    52,274    14,160
drop_non_positive_kd          52,274    52,272         2
drop_assay_ceiling            52,272    52,239        33
drop_censored_10um            52,239    30,055    22,184
collapse_duplicate_pairs      30,055    25,224     4,831
high_pkd                      25,224    25,224         0   (kept, undecided)
```

```
pairs ........................ 25,224   (was 46,083)
unique drugs ................. 10,550   (was 10,636)
unique proteins (sequence) ... 1,409    (was 1,412)
matrix density ............... 0.170%   (was 0.307%)
pKd mean / std ............... 6.482 / 1.525   (was 5.779 / 1.302)
pairs with repeat measurements 2,375, of which 842 disagree by >1 log unit
largest single pKd value ..... 2.90% of pairs  (was 45.27%)
```

The spike is gone: no value now accounts for more than 2.9% of the data, against
45.27% before.

**Two numbers differ from the estimate given before implementation**, both
because the drop is applied per row rather than per collapsed pair:

- 25,224 pairs, not the 25,223 predicted. One pair whose *median* was exactly
  5.0 holds genuine readings either side of the cut-off; filtering after collapse
  would have thrown it away, filtering rows keeps it.
- pKd mean/std is 6.482/1.525, not the predicted 6.423/1.477. Mixed pairs now
  keep their genuine reading instead of a median dragged toward 5.0, which
  shifts the surviving distribution slightly tighter-binding. This is the
  ordering decision above doing exactly what it was chosen to do.

**Limitations, to be stated in the README**

- **45% of the dataset was discarded on an unverified hypothesis.** The claim
  that 10,000 nM encodes "no measurable binding" has not been checked against
  BindingDB's documentation or conventions, and no individual record was
  inspected. `--censored keep` reproduces the full dataset.
- The benchmark now contains **no non-binders**, so it no longer resembles a
  real screening campaign. Models trained on it cannot be asked "does this pair
  bind at all?" — only "how tightly, given that it does".
- Genuine measurements that really were 10 µM were discarded along with the
  sentinels. They cannot be told apart from the value alone.
- Smaller spikes remain and were **not** addressed: 322 pairs sit at exactly
  pKd 4.0 (100 µM) and 663 at pKd 6.0, which may be further round-number
  cut-offs. Hypothesis only; not investigated.
- All six M1 splits must be regenerated against the smaller table before M2.

---

## M1 regeneration - splits rebuilt on the censored-dropped table

**Date:** 2026-12-22 · **Status:** done. Supersedes the retention numbers in the
M1 follow-up entry.

Dropping the 10 uM censored rows (decision 7) cut the table from 46,083 pairs to
25,224, so every split count measured earlier was stale. Regenerated at seed
20251222 on 25,224 pairs, 10,525 drug IDs, 1,409 sequences, 5,055 scaffolds and
689 MMseqs2 clusters:

```
split                train   valid    test  dropped    kept
random               17657    2522    5045        0   100%
new_drug             17688    2507    5029        0   100%
new_protein          17656    2518    5050        0   100%
both_new             12338     225    1009    11652    54%
scaffold             17625    2441    5158        0   100%
protein_cluster      17601    2663    4960        0   100%
```

**The earlier figures (random 32258/4608/9217, both_new 22670/439/1867,
protein_cluster 32916/4347/8820 and the rest) are superseded** and are kept in
the M1 follow-up entry only as the record of what the undropped table gave.

`both_new` retention stayed at **54%**, unchanged from both the 46,083-pair table
and the synthetic fixture. Three different datasets, same figure - further
evidence that the earlier "sparsity will collapse it" reasoning was wrong.

### both_new's validation set is now too small to tune on finely

Flagged in advance by the second session, and confirmed with numbers. Bootstrap
of RMSE under a constant predictor, 4,000 resamples:

```
both_new valid   n=  225   RMSE 95% CI width 0.276 pKd
both_new test    n= 1009   RMSE 95% CI width 0.135 pKd
random   valid   n= 2522   RMSE 95% CI width 0.082 pKd
```

**Any tuning difference below roughly 0.28 pKd on `both_new` validation is
indistinguishable from noise** - about three times the resolution available on
the random split. M3 can therefore make only coarse hyperparameter choices in
the hardest setting, which is exactly the setting where the choice matters most.

The honest options are to accept the limit and state it, or to tune on a less
severe split and apply the result to `both_new` unchanged. **The second is
preferable**: tuning per split on 225 noisy pairs invites selecting on noise and
reporting it as a result. No decision is needed from the owner here, but
whichever is done must be stated in M3.

### Drug identity checked, and it is safe

The protein-identity bug prompted the same check on the drug side. The
dangerous direction is clean:

```
SMILES carrying >1 Drug_ID : 0      <- would split one molecule across train/test
Drug_IDs carrying >1 SMILES: 25     <- merges near-identical molecules
missing Drug_ID            : 0
```

Because no structure appears under two IDs, keying drugs on `Drug_ID` **cannot**
place one molecule in both train and test. The 25 IDs carrying several
structures are stereochemistry or protonation variants (for example ADP written
with and without an explicit phosphate stereocentre), which groups near-identical
molecules together and makes the cold-drug split slightly *stricter* than
necessary. Conservative, not leaky.

Recorded so this is not "fixed" later into something that leaks. Keying drugs on
structure would be defensible too, but it is not required and it would make the
split weaker, not stronger.

**Reconciliation of a statistic:** `prepare_data.py` reports "unique drugs" as
distinct **SMILES** (10,550), while the splits count distinct **Drug_ID**
(10,525). Both are correct; they answer different questions. Worth stating
explicitly in M4 so the two numbers do not look like an error.

---

### Method decision: tune once, carry across

Agreed between both sessions and recorded in `docs/splits.md` so it is not left
as a footnote in one milestone entry: hyperparameters are chosen on one split's
validation set (`random` or `new_drug`) and applied to all six unchanged.
`both_new` validation cannot support per-split tuning - 225 pairs, RMSE 95% CI
0.276 pKd wide - so tuning there would select on noise. M3 and M4 must both
state this.

**Identity audit reconciled across stages.** The count of sequences carrying
more than one `Target_ID` is **2 on the raw file and 1 after cleaning** - one
of the two lost its rows to deduplication and censoring. Both figures are
correct for their stage; noted because they otherwise look like a contradiction
between entries. The count that matters for leakage, structures carrying more
than one `Drug_ID`, is **0** at both stages.

---

## Decision 7 verified against BindingDB's documentation

**Date:** 2026-12-22 · **Status:** the censoring hypothesis is **confirmed as a
mechanism** by BindingDB's own file-format specification. Decision 7 stands, and
the README can now cite a source instead of calling it a hypothesis.

Decision 7 dropped 22,184 rows on the reasoning that 10,000 nM is a screening
cut-off rather than a measurement. That reasoning was explicitly unverified. It
has now been checked.

**What the source says.** BindingDB, *Tab-Separated Value (TSV) Files from
BindingDB*, 7 July 2025, in the column definitions:

> **Kd (nM)** Real. >0 (values are occasionally reported as ">X", where X is
> Real, following the source format.)

The same sentence appears for `Ki (nM)`, `IC50 (nM)` and `EC50 (nM)`.

Two things follow directly:

1. **Censored affinities exist in BindingDB and are real.** "Weaker than X" is a
   normal, documented kind of record, not a data-entry error.
2. **The qualifier lives inside the value column, as text.** The TSV has no
   separate relation field, so `">10000"` is the literal cell contents. Any
   consumer that coerces that column to a number must either drop the row or
   strip the `>`.

TDC's `bindingdb_kd.tab` is numeric throughout — 0 of 66,434 `Y` values fail to
parse as a float. So TDC did one of those two things, and the distribution says
which:

```
exactly         10 nM :    192  ( 0.29%)
exactly        100 nM :    203  ( 0.31%)
exactly      1,000 nM :    759  ( 1.14%)
exactly     10,000 nM : 32,204  (48.48%)   <-
exactly    100,000 nM :    493  ( 0.74%)
exactly  1,000,000 nM :     87  ( 0.13%)
exactly 10,000,000 nM :     33  ( 0.05%)
```

This is not a general preference for round numbers: every other decade sits
below 1.2%, while one specific value — the standard 10 µM screening
concentration — holds nearly half the file. Had TDC dropped qualified rows, that
peak could not exist. The `>` was stripped and the threshold kept as though it
were a measurement.

**Why this matters beyond this project:** TDC's documentation does not mention
qualifiers, filtering or censoring anywhere, and `harmonize_affinities` addresses
only duplicate pairs. A user taking `BindingDB_Kd` at face value trains on a
label where 48% of rows mean "no binding detected" and nothing warns them.

**What is still NOT verified, and cannot be from this file:** which individual
rows carried a `>`. Stripping is irreversible, and TDC's export keeps no
provenance columns — no `Curation/DataSource`, no assay identifier. The
inference is from the aggregate distribution plus the documented mechanism, not
from any single record. Confirming row by row would mean re-downloading
BindingDB's own TSV (434 MB non-binned plus 162 MB binned, as of 2026-12-10) and
re-joining on ligand and target, which is out of proportion to the decision it
would confirm.

**A second, smaller sentinel is now visible and is NOT handled:** 493 raw rows
at exactly 100,000 nM (100 µM), which survive cleaning as 322 pairs at pKd 4.0.
The same argument applies to them, but at 0.74% of rows the evidence is far
weaker than for the 10 µM peak and the effect on any metric is small. Flagged
for the owner; nothing done.

**Source:** <https://www.bindingdb.org/rwd/bind/chemsearch/marvin/BindingDB-TSV-Format.pdf>
(linked from <https://www.bindingdb.org/rwd/bind/info.jsp>). The download page
also documents a related split: as of late 2026 BindingDB ships "binned data"
— "affinities (e.g. IC50s) specified with > and/or < signs in the source
document" — in a separate `BindingDB_All_Bin` file from the non-binned data.

---

## The 10 uM censoring hypothesis is CONFIRMED, citation verified independently

**Date:** 2026-12-22 · **Status:** no longer a hypothesis. Safe to cite.

Raised by the second session and **verified here from the primary source rather
than taken on report**, because the brief forbids invented citations and this one
is headed for the README.

**Source:** *Tab-Separated Value (TSV) Files from BindingDB*, July 7, 2025,
section "Columns in a BindingDB TSV file".
URL: `https://bindingdb.org/rwd/bind/chemsearch/marvin/BindingDB-TSV-Format.pdf`
(linked from the Download page; the paths tried first all returned 404).

Verbatim, character for character:

> Kd (nM) Real. >0 (values are occasionally reported as ">X", where X is Real,
> following the source format.)

`Ki (nM)`, `IC50 (nM)` and `EC50 (nM)` carry **identical** wording. So an
inequality qualifier is stored inside the value column as text, and a consumer
coercing that column to a number must either drop the row or strip the sign.
TDC's export is numeric throughout - 0 of 66,434 values fail to parse - so the
sign was stripped and the threshold kept as though it were measured.

The distribution shows which threshold:

```
exactly         1 nM :  1,270  ( 1.91%)
exactly        10 nM :    192  ( 0.29%)
exactly       100 nM :    203  ( 0.31%)
exactly     1,000 nM :    759  ( 1.14%)
exactly    10,000 nM : 32,204  (48.48%)   <- 10 uM
exactly   100,000 nM :    493  ( 0.74%)
exactly 1,000,000 nM :     87  ( 0.13%)
exactly 10,000,000 nM:     33  ( 0.05%)
```

**Correction to the supporting argument.** The claim as first put was that "every
other decade is under 1.2%". That is wrong: **1 nM is 1.91%**, higher than the
1.2% ceiling asserted. The conclusion survives easily - 48.48% against the next
highest at 1.91% is still a 25-fold gap, far outside any round-number preference
- but the stated premise was inaccurate and is corrected here rather than
repeated. The 1 nM bump may itself be a lower-limit sentinel ("<1 nM"); that is
a hypothesis and has not been investigated.

This also retro-justifies decision 4: the 33 rows at 1e7 nM are the same
phenomenon at the opposite end of the scale, so "right-censored, drop it" was the
correct reading before the citation existed.

**Important limit on what the citation covers.** The document is dated July 7,
2025 and makes **no mention** of binned files or lower/upper limit columns.
BindingDB's current Download page states that "as of late 2026" the TSV has been
split into non-binned and binned files, where binned means affinities specified
with > or < signs, and that the binned file's columns "represent lower and upper
limits". So the cited format describes the schema TDC exported from, **not**
necessarily BindingDB's current release. Anyone re-deriving this dataset from a
2026-or-later BindingDB download will meet a different layout, in which the
qualified values are separated out rather than mixed in. State this in
limitations.

**Still unverifiable from this file:** *which* rows carried a ">". Stripping is
irreversible and TDC keeps no provenance column. Settling it row by row means
re-downloading BindingDB's own TSV (~434 MB non-binned plus ~162 MB binned as of
2026-12-10) and re-joining. Out of proportion to what it would settle, but it is
the only route, and the limitation stands either way.

### Decision 9 - a second sentinel at 100,000 nM, OPEN

**Status:** raised, not decided, nothing done.

493 raw rows sit at exactly 1e5 nM (100 uM), surviving as **322 pairs at exactly
pKd 4.0**. The same censoring argument applies, but the evidence is far weaker:
0.74% is within the range of ordinary round-number reporting, and unlike the 10
uM spike it does not stand out from its neighbours. Small enough to block
nothing - after decision 7 no single value exceeds 2.90% of the table.

---

## M2 — the three baselines

**Date:** 2026-12-22 · **Status:** implemented, run on all six splits,
committed. 107 fast tests pass.

**What was done**

- `dpb/metrics.py` — RMSE, MAE, Pearson, Spearman, and a bootstrap RMSE
  interval, so every model is scored identically and the noise is visible.
- `dpb/baselines.py` — the three baselines behind one `fit`/`predict`
  interface.
- `dpb/similarity.py` — Morgan/Tanimoto for drugs, 3-mer cosine for proteins,
  plus a Needleman-Wunsch used only to justify not using alignment.
- `scripts/benchmark_similarity.py` — the protein-similarity comparison the
  brief requires before choosing.
- `scripts/run_baselines.py` — tunes, freezes, evaluates, and writes the
  committed report assets.
- `tests/test_baselines.py` — 21 tests.

**Why these choices**

| Choice | Reason |
| --- | --- |
| 3-mer cosine for proteins, not alignment | Measured, not assumed — see the benchmark below. |
| Similarities multiplied, not averaged | A pair must be close on **both** sides to count. A familiar drug against an unrelated protein says nothing about affinity, but an average would still score it highly. |
| Weighted by `(sim_drug × sim_protein) ** power`, `power` tuned | Raising the weight to a power sharpens the neighbourhood: at `power=3` a neighbour at similarity 0.9 counts ~1.4× one at 0.8, rather than 1.1×. Chosen on validation, not by taste. |
| Correlations return NaN for a constant predictor | Pearson and Spearman divide by the standard deviation of the predictions, which is zero for `global_mean`. Printing `0.0` would read as a measured result; the table prints `n/a`. |
| Report `RMSE / floor` beside raw RMSE | Each split's test set has a different label spread, so raw RMSE is **not** comparable across splits. Dividing by the same split's `global_mean` RMSE isolates difficulty from spread. |
| Tuned once on `random`, carried everywhere unchanged | Per `docs/splits.md`. Not re-argued here. |
| Report assets written to `docs/assets/` | `results/` and `figures/` are gitignored working output. The README must be able to read its own numbers and charts, so the report-facing copies are committed. |

### The protein-similarity benchmark

`python scripts/benchmark_similarity.py`, on the 1,409 real sequences:

```
3-mer, full 1409 x 1409 matrix ............ 0.83 s
alignment, measured .................... 117 ms per pair
full 991,936-pair matrix, measured ........ 32.2 h
  ... assuming a 100x C library (parasail) ~0.32 h
Spearman(alignment, 3-mer), random pairs .. 0.325
Spearman(alignment, 3-mer), near pairs .... 0.973
```

The first agreement number looked damning and is the wrong one to use. Random
pairs of proteins are almost all unrelated — their mean normalised alignment
score is **-1.526**, i.e. deep in gap-penalty territory — so correlating over
them is correlating noise with noise. The baseline never consults those pairs;
it ranks each test protein's *closest* training proteins. Measured on the pairs
the 3-mer measure actually calls similar (top 0.1%), the two agree at
**Spearman 0.973**.

So the cheap measure is faithful exactly where it is used, and ~140,000× faster.
The alignment figure is a pure-Python Needleman-Wunsch, which is honest about
this environment but not the best achievable; the JSON reports the C-library
extrapolation too and labels it an assumption.

**Limitation:** 3-mer similarity is a bag-of-words measure. It sees shared local
composition, not alignable structure, so it cannot recognise a remote homolog
whose 3-mer composition has drifted. The near-pair agreement says it ranks close
relatives correctly, **not** that it finds all of them.

### A bug the tests caught before any result was produced

The nearest-neighbour model first computed protein similarity from
`Protein_Key`. That column is a **SHA-1 hash of the sequence** — hashing
destroys precisely the similarity being measured. Every protein pair scored ~0,
so every prediction silently fell back to the training mean, and the model would
have reported itself as "no better than the global mean" on every split.

It failed `test_nearest_neighbour_recovers_an_exact_training_pair`, which asserts
that a test pair identical to a training pair returns that pair's label. Without
that test the result would have been a plausible, publishable, wrong number.
Fixed: similarity is computed from `Target` (the sequence) and only *grouped* by
`Protein_Key`.

### Results

Test sets, touched once, with hyperparameters frozen on `random` validation
(`entity_mean drug_weight=0.5`, `nearest_neighbour top_k=15 power=3.0`). Full
table in `docs/assets/m2_results.md`, chart in `docs/assets/m2_baselines.png`,
raw numbers in `docs/assets/m2_baseline_results.json`.

RMSE relative to each split's own global-mean floor — lower is better, 1.000
means the model has learned nothing:

| Split | entity_mean | nearest_neighbour |
| --- | ---: | ---: |
| random | 0.744 | **0.600** |
| new_drug | 0.807 | **0.672** |
| scaffold | 0.807 | **0.719** |
| new_protein | 0.899 | **0.894** |
| protein_cluster | **0.930** | 0.996 |
| both_new | 1.000 | **0.935** |

**What this says, and all of it is a measured result rather than a hypothesis:**

- **The ordering the project set out to demonstrate is there.** The
  nearest-neighbour model removes 40% of the baseline error on random pairs and
  essentially none of it on held-out protein clusters.
- **Generalising to new proteins is the hard problem; new drugs are much
  easier.** `new_drug` costs the nearest-neighbour model 0.072 of relative RMSE
  against `random`; `new_protein` costs it 0.294. Scaffold splitting, the
  stricter drug-side test, is barely harder than `new_drug` (0.719 vs 0.672).
- **A negative result: on `protein_cluster` the nearest-neighbour model is
  beaten by the far simpler entity-mean model** (0.996 vs 0.930) and is
  statistically indistinguishable from predicting the training mean (CI
  1.296–1.355 against the floor's 1.298–1.364). Once no similar protein is
  available, chemical similarity alone misleads: it confidently transfers an
  affinity measured against a different protein family.
- **Spearman degrades faster than RMSE.** From 0.780 on `random` to 0.248 on
  `protein_cluster` — the ranking collapses even where RMSE looks survivable.
- **`entity_mean` equals `global_mean` exactly on `both_new`** (RMSE 1.460,
  identical to three decimals). Not a coincidence and not a bug: the coverage
  counters show 1,009 of 1,009 test pairs fall into "neither entity seen", so
  the model *is* the global mean there, by construction. A useful correctness
  check on the split.
- **Nearest-neighbour fallback rate tracks difficulty**, 2.3% on `random` to
  33.0% on `protein_cluster` — a direct measure of how often there is no
  usable neighbour at all.

**Limitations**

- One seed. The brief requires five seeds for M3; these baselines are
  deterministic given a split, but the *split* is not, and the spread across
  seeds has not been measured.
- Hyperparameters were tuned on `random` only, so no split except `random` has
  its best possible settings. That is deliberate and argued in `docs/splits.md`,
  but it means these numbers are a floor for each model, not its ceiling.
- `both_new` test is 1,009 pairs and its CIs are correspondingly wide
  (±0.07). The nearest-neighbour advantage there (0.935) overlaps the floor's
  interval and should not be read as established.
- The nearest-neighbour candidate generation only considers the 40 most similar
  training drugs. Raising it was not tested, so a small amount of head-room may
  be unmeasured.

### Tutor checkpoint — M2 comprehension questions, unanswered

1. On `protein_cluster`, nearest-neighbour scores 0.996 and entity-mean 0.930.
   Why does the more sophisticated model lose, and what does entity-mean still
   know that it does not?
2. `global_mean` has a different raw RMSE on every split (1.331 to 1.521) even
   though it is the same model. What differs?
3. Why is Spearman reported as `n/a` rather than `0.0` for `global_mean`?

---

### M2 vindicates the protein_cluster split (M1 cross-check)

Verified against the committed metrics in `docs/assets/m2_baseline_results.json`,
not taken on report. On `protein_cluster` the nearest-neighbour baseline scores
RMSE 1.325 (95% CI 1.296-1.355) against a global-mean floor of 1.331
(1.298-1.364) - **complete overlap, so it is statistically indistinguishable
from having learned nothing** - while the far simpler entity-mean model scores
1.237 (1.204-1.270), which does not overlap the floor. Nearest-neighbour also
loses on ranking there, Spearman 0.248 against 0.265.

This is the clearest evidence so far that the grouped protein split does what M1
built it for. Chemical similarity alone can carry affinities across protein
families when a similar protein is available, and misleads once one is not. A
random split would have hidden this completely: the same model scores 0.600 of
the floor there.

It also makes the `protein_cluster` split the most informative of the six, and
it is the one built on MMseqs2 clustering - which the earlier comparison showed
the 3-mer approximation would have loosened, leaving leakage that would have
flattered exactly this result.

**Tune-once-carry-across is now load-bearing rather than theoretical.** The
second session reports the chosen nearest-neighbour setting (`top_k=15`,
`power=3.0`) sat within 0.01 RMSE of two other settings even on 2,522 random
validation pairs. On `both_new`'s 225 pairs the choice would have been
meaningless.

---

## M3 — ESM-2 + Morgan MLP

**Date:** 2026-12-22 · **Status:** implemented, five seeds on all six splits,
committed. 119 fast tests pass. **The headline is a negative result: the neural
model is beaten by the M2 baselines on every split, and by predicting the
training mean on the two hardest.**

Started before the M2 comprehension questions were answered, on the owner's
explicit instruction ("Go on to M3"). The brief says to wait; the owner
overruled it. The three questions are still open.

**What was done**

- `dpb/features.py` — ESM-2 mean-pooled embeddings and Morgan bit vectors.
- `scripts/embed_proteins.py` — embeds each unique protein once, cached to
  `data/protein_embeddings.npz`.
- `dpb/mlp.py` — the MLP, with early stopping and per-block feature scaling.
- `scripts/run_mlp.py` — tunes, freezes, runs five seeds per split.
- `tests/test_mlp.py` — 12 tests.
- `fair-esm==2.0.0` pinned; `docs/setup.md` documents the weight download.

**Why these choices**

| Choice | Reason |
| --- | --- |
| `esm2_t6_8M_UR50D`, the smallest ESM-2 | Measured: 7.3 min to embed 1,409 sequences against ~14 for the 35M model, inside a 30-minute step budget. The brief asks for a small model. |
| `fair-esm`, not `transformers` | A pure-Python package that loads the weights through `torch.hub`, against a dependency tree of tokenizers, safetensors and accelerate for a model called in one line. |
| Mean-pooling the final layer | The standard cheap sentence-vector for a protein. It discards **where** in the sequence anything happened, which is exactly what a binding site is. Recorded as a limitation, not defended as ideal. |
| Feature blocks standardised separately, on training rows only | Fingerprint bits are 0/1 and ESM-2 dimensions are unbounded reals; unscaled, the protein block dominates the first layer by magnitude alone. Fitting the scaler on all rows would leak the test distribution — there is a test for this. |
| A 4-point hyperparameter grid | A fit costs ~40 s and five seeds across six splits is 30 fits. Given the budget, knowing the seed spread matters more than a finer scan. This is a real constraint on the result and is listed as a limitation, not hidden. |
| Early stopping on validation, best weights restored | The stopping epoch is a hyperparameter and must not be chosen on test. |

**Truncation, as the brief requires documenting:** ESM-2 has 1,024 positional
embeddings, two taken by the start and end tokens, so 1,022 residues. **171 of
1,409 sequences (12.1%) are longer and were cut**, discarding a median of 274
residues and at most 3,106. Nothing guarantees the binding site lies in the part
kept; a protein whose relevant domain is C-terminal is represented by the wrong
half of itself.

### Results

Test RMSE, mean of five seeds. Lower is better; `floor` is M2's `global_mean`
on the same split.

| Split | floor | entity_mean | nearest_neighbour | **MLP** | MLP / floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| random | 1.515 | 1.127 | **0.909** | 0.980 ± 0.009 | 0.647 |
| new_drug | 1.521 | 1.228 | **1.022** | 1.316 ± 0.045 | 0.865 |
| scaffold | 1.487 | 1.200 | **1.069** | 1.348 ± 0.022 | 0.907 |
| new_protein | 1.474 | 1.325 | 1.317 | **1.315 ± 0.044** | 0.893 |
| protein_cluster | 1.331 | **1.237** | 1.325 | 1.370 ± 0.037 | **1.030** |
| both_new | 1.460 | 1.460 | **1.364** | 1.587 ± 0.037 | **1.087** |

**The MLP does not win anywhere.** It ties on `new_protein` (1.315 against
1.317, well inside one standard deviation) and loses everywhere else. On
`protein_cluster` and `both_new` it is **worse than predicting the training
mean** — ratios above 1.000.

**One nuance that cuts the other way.** On the two protein-generalisation
splits the MLP has the *highest measured* Spearman of any model: 0.514 against
0.502 on `new_protein`, and 0.282 against 0.265 and 0.248 on `protein_cluster`.
So it orders pairs at least as well as anything else there while scoring worse
on RMSE — poorly calibrated predictions rather than no signal at all.

**Correction to the first version of this entry, which overclaimed.** It said
the MLP "has the best Spearman", unqualified. The `protein_cluster` margin is
**0.017** over `entity_mean`, against a seed spread of 0.008, and no interval
had been computed for any Spearman value. Being highest as measured is not the
same as being better, and this project's whole argument is about not making
that slide. Raised by the other session. Now quantified rather than hedged.

### Is the MLP's ranking advantage real? Mostly not.

`scripts/compare_rankings.py`, paired bootstrap on the saved test predictions,
2,000 resamples. Paired because the models share a test set; each resample also
draws one of the MLP's five seeds, so the interval covers sampling **and** seed
noise. An interval containing zero means unresolved at this test size, not that
the models are equal.

| Split | Comparison | Difference | 95% CI | Verdict |
| --- | --- | ---: | :---: | --- |
| protein_cluster | mlp − entity_mean | +0.018 | −0.015 … +0.051 | **unresolved** |
| protein_cluster | mlp − nearest_neighbour | +0.034 | −0.002 … +0.069 | **seed-dependent, unresolved** |
| protein_cluster | nearest_neighbour − entity_mean | −0.016 | −0.043 … +0.010 | **unresolved** |
| new_protein | mlp − entity_mean | +0.112 | +0.018 … +0.155 | real |
| new_protein | mlp − nearest_neighbour | +0.012 | −0.083 … +0.054 | **unresolved** |
| scaffold | mlp − nearest_neighbour | −0.114 | −0.149 … −0.077 | real (MLP worse) |
| both_new | mlp − nearest_neighbour | −0.036 | −0.130 … +0.043 | **unresolved** |

### Second correction — the one survivor was noise too

**Date:** 2026-12-22. The table above kept `mlp − nearest_neighbour` on
`protein_cluster` as real: +0.034, interval +0.002 to +0.066. It cleared zero by
0.002. The other session re-ran the procedure from the saved predictions
changing **only the bootstrap's own RNG seed**, and the verdict flipped.
Reproduced here independently, nine seeds, 2,000 resamples, everything else
identical:

| Bootstrap RNG seed | Difference | 95% CI | Verdict |
| ---: | ---: | :---: | --- |
| 0 | +0.0345 | +0.0026 … +0.0689 | excludes zero |
| 1 | +0.0341 | +0.0014 … +0.0661 | excludes zero |
| 4 | +0.0340 | +0.0004 … +0.0677 | excludes zero |
| **12345** | **+0.0336** | **−0.0018 … +0.0655** | **crosses zero** |
| 99999 | +0.0334 | +0.0024 … +0.0666 | excludes zero |

The point estimate is stable to three decimals. The *conclusion* is not. At
20,000 resamples on seed 0 the interval is +0.0015 to +0.0676 — still pinned
against zero, which confirms rather than settles it. **A finding whose
significance depends on which random seed was picked is not a finding.**

**Fixed in code, not just in prose.** `robust_difference` in `dpb/metrics.py`
now repeats every comparison across nine bootstrap RNG seeds and reports it as
resolved only if **all nine agree**; the interval printed is the **widest** of
the nine, not the most flattering. Seed 12345 is in that list deliberately —
removing the seed that exposed this would be choosing the seeds that give the
answer we liked. `test_robust_difference_refuses_a_seed_dependent_verdict`
pins the behaviour.

Re-run result: **9 of 18 comparisons resolved**, and **every ranking comparison
on `protein_cluster` is unresolved**, the marginal one flagged seed-dependent
at 89% agreement.

**Multiplicity, raised by the other session and left open deliberately.** The
file holds 18 comparisons at 95% with no correction, so roughly one apparent
effect is expected by chance even if nothing is real — and the single marginal
survivor was exactly what that predicts. Whether M4 applies a formal correction
or presents the whole table as exploratory is a presentation decision for the
owner. It is recorded in `ranking_comparison.json` under `multiplicity` with
`correction_applied: null` so it cannot be forgotten, and is **not** silently
applied.

**Two overclaims in one entry, same cause.** Both times the most favourable
reading of a small number was taken, and both times the number did not support
it. Recorded as a pattern, not as two separate slips.

**So the corrected claim is narrower than the original.** On `protein_cluster`
**no ranking comparison survives at all** — not the `entity_mean` one this
entry originally led with, and not the `nearest_neighbour` one the first
correction kept. The only MLP ranking advantage left anywhere is over
`entity_mean` on `new_protein` (+0.112, resolved across all nine seeds).
Everywhere else its ranking is either indistinguishable or, on `scaffold` and
`new_drug`, resolved as clearly **worse** than nearest-neighbour.

The underlying observation holds regardless: the MLP's RMSE on
`protein_cluster` is worse than predicting the mean while its ranking is not,
and that divergence is the finding. The error metric and the correlation metric
disagree about the same five runs, which is the clearest argument this project
has for always reporting both.

`entity_mean` on `both_new` is a constant predictor, so its Spearman and every
comparison against it are undefined. The code returns NaN and the table prints
"constant predictor" — this is the case `test_bootstrap_returns_nan_for_a_
constant_predictor` pins.

**Method limitation:** a bootstrap interval still assumes the test set is a
sample from the population of interest. On the grouped splits it is a sample of
*these* protein clusters; a different clustering would give a different test
set, and that variance is not in these intervals.

**Seed spread earns its keep.** Standard deviations run 0.009 to 0.045. On
`new_protein`, single seeds gave 1.284 to 1.392; seed 3 stopped after 7 epochs
and produced the worst run of the set. Reporting any one of those as "the
result" would have been luck, in either direction.

**Why it might be losing — all hypotheses, none tested:**

- The tuning budget is four configurations on one split. The chosen setting may
  simply be poor.
- The smallest ESM-2 may not carry enough signal; the 35M model was rejected on
  time, not on quality.
- Mean-pooling discards position, which is where binding happens.
- The nearest-neighbour baseline exploits something an MLP must learn from
  scratch: when a test pair closely resembles a training pair, copying its
  label is near-optimal, and 25,224 pairs may be too few to learn that mapping
  parametrically.
- No per-split tuning, by design (`docs/splits.md`), so no split has its best
  settings.

**What is NOT claimed:** that deep learning cannot beat these baselines on this
data. A larger ESM-2, attention pooling, a wider search or more data could all
change this. What is measured is that *this* model, under *these* constraints,
does not — and that a reader should distrust any paper reporting only a random
split, where this same model looks respectable at 0.647 of the floor.

**Limitations**

- One split seed. Five *model* seeds per split, as the brief requires, but the
  split itself is fixed at 20251222, so split-to-split variation is unmeasured.
- The 4-point grid, as above.
- `both_new` test is 1,009 pairs; its differences are the least reliable.
- The MLP sees a truncated protein for 12.1% of sequences.

### Tutor checkpoint — M3 comprehension questions, unanswered

1. The MLP has the best Spearman on `protein_cluster` but the worst RMSE. What
   does that combination tell you about its predictions?
2. Why does `both_new` show the MLP at 1.087 of the floor — worse than a model
   that ignores the input entirely? What has it learned that actively hurts?
3. The brief asks for five seeds. What would reporting `new_protein` seed 2
   alone (1.284) have implied, and why is that not a result?

---

### M3 cross-check: the split ordering survives a fourth model, and a calibration split opens up

Verified against `docs/assets/m3_mlp_results.json`, not taken on report. The
ESM-2 + Morgan MLP wins on no split and ties on one, and on the two protein
splits it does **worse than ignoring the input entirely**: `protein_cluster`
1.370 against a floor of 1.331 (1.030 of floor), `both_new` 1.587 against 1.460
(1.087). The difficulty ordering M1 predicted is intact under a fourth model,
and `protein_cluster` remains the discriminating split - still the only one
where a model scores worse than the floor.

**The finding that matters is the divergence between ranking and magnitude.**
On both protein splits the MLP has the best Spearman of any model while scoring
the worst RMSE:

```
                 Spearman: MLP   entity_mean   nearest_nb      RMSE / floor
protein_cluster        0.282         0.265        0.248            1.030
new_protein            0.514         0.402        0.502            0.893
```

So it is **badly calibrated rather than signal-free**: it orders drug-protein
pairs better than anything else tried while getting the absolute pKd wrong. A
paper reporting only Spearman on `protein_cluster` could truthfully call this
the best model, and a paper reporting only RMSE could truthfully call it worse
than useless. Both would be citing the same five runs. This is the clearest
argument in the project for reporting a correlation metric and an error metric
together, and it was only visible because both were recorded.

**Caveat, recorded so it is not overclaimed later.** On `protein_cluster` the
margin is 0.282 against 0.265, a gap of 0.017, with a seed spread of 0.008 and
**no confidence interval computed for the M2 Spearman values**. "Best Spearman"
is true as measured but has *not* been shown to be outside noise. The
`new_protein` gap over entity_mean (0.514 vs 0.402) is wide; the one over
nearest-neighbour (0.502) is not. M4 must either compute CIs for Spearman or
state the comparison as unresolved.

**Hypothesis for M5, explicitly untested.** A model that ranks well but scores
badly is the profile a monotone recalibration fixes, because rank-preserving
rescaling cannot change Spearman but can change RMSE. Two candidate M5
directions follow from that - recalibrating MLP predictions on validation, or
combining the MLP's ranking with entity-mean magnitudes. **Neither has been
tried and neither is predicted to work**; they are recorded as leads grounded in
a measured observation, not as results.

Also logged from M3: five seeds justified themselves, now documented in
`docs/splits.md` next to the tune-once rule; and ESM-2's 1,022-residue limit
truncates 171 of 1,409 sequences (12.1%), median 274 residues discarded, max
3,106, with nothing guaranteeing the binding site survives.

Correctly **not** claimed by the second session: that deep learning cannot beat
these baselines on this data. The grid was 4 points on one split, the ESM-2 is
the smallest released, and mean-pooling discards position.

---

### The last surviving protein_cluster ranking claim is Monte-Carlo noise

**Disproved here, by re-running the second session's own bootstrap under
different RNG seeds.** Its retraction of "best Spearman" was correct and its
numbers reproduce exactly. But the one protein_cluster comparison reported as
surviving - `mlp - nearest_neighbour`, +0.034, 95% CI [+0.002, +0.066], labelled
"real, barely" - clears zero by 0.002, which is inside the Monte-Carlo error of a
2,000-resample bootstrap.

Recomputed from `docs/assets/{m2,m3}_predictions.npz`, same paired procedure,
same seed pooling over the MLP's five model seeds, n=4,960, varying only the
bootstrap RNG seed:

```
rng seed     0: +0.0345  [+0.0026, +0.0689]  excludes 0
rng seed     1: +0.0341  [+0.0014, +0.0661]  excludes 0
rng seed     2: +0.0342  [+0.0025, +0.0660]  excludes 0
rng seed     3: +0.0339  [+0.0024, +0.0662]  excludes 0
rng seed     4: +0.0340  [+0.0004, +0.0677]  excludes 0
rng seed 12345: +0.0336  [-0.0018, +0.0655]  CROSSES 0
```

The point estimate is stable at +0.034; **the conclusion is not.** The lower
bound wanders between +0.0026 and -0.0018, so whether this comparison is
"significant" depends on the RNG seed rather than on the data. Raising to 8,000
resamples on seed 0 gives [+0.0014, +0.0679], still within noise of zero.

**Therefore: no ranking comparison on `protein_cluster` is resolved.** Report it
as unresolved, not as "real, barely". A result whose sign of conclusion flips
with a bootstrap seed is not a result.

**Multiplicity, not previously accounted for.** `ranking_comparison.json` holds
18 comparisons at 95%, so roughly one false positive is expected by chance with
no correction applied. The single marginal survivor is exactly what multiplicity
predicts. No correction has been made; M4 should either apply one or report the
comparisons as exploratory. Recording this rather than fixing it, because the
honest fix is a decision about how the results are framed.

**What this does NOT touch.** The RMSE/Spearman divergence stands: on
`protein_cluster` the MLP's RMSE is worse than predicting the training mean
(1.370 against 1.331) while its Spearman is not worse than the other models'.
The finding is that error and ranking disagree, and it never depended on the MLP
ranking *best* - only on it not ranking worse while scoring worse. The retracted
claim was a stronger one layered on top.

**Confirmed unchanged:** the M2 rerun that regenerated the prediction files
reproduces the verified RMSEs to four decimals (protein_cluster 1.3309 / 1.2373 /
1.3252; both_new entity_mean 1.4599). `entity_mean` on `both_new` now reports
Spearman NaN, correctly - it is a constant predictor there, which is the
construction consequence already documented in `docs/splits.md`.

---

### Verdict diff across the seed-stability fix, and why it does not address multiplicity

**Asked for by the second session and checked against the pre-fix artifact**
recovered from commit `aa9dd76`, since a comparison that silently changed state
under a new rule is worth finding before a reviewer does.

**Answer to the question asked:** `new_drug mlp - entity_mean` was **always
unresolved**. Pre-fix +0.037 [-0.012, +0.078], post-fix unresolved at 0% seed
agreement. It did not change state.

**Exactly one of the eighteen verdicts changed:**

```
protein_cluster  mlp - nearest_neighbour   resolved -> seed-dependent (89% agreement)
```

Every other comparison kept its verdict, and 9 of 18 are resolved as reported.
The rule is therefore well targeted rather than blunt: it removed the one
comparison that was fragile and left the other seventeen alone.

A detail neither of us had looked at: **seed agreement is bimodal.** Every
resolved comparison agrees across 9 of 9 seeds, every unresolved one across 0 of
9, and exactly one sits between at 89%. So there is no population of borderline
comparisons - the marginal zone contains a single member, the one already found.

**But this does NOT reduce the multiplicity concern, and the two must not be
conflated.** All nine bootstrap seeds resample *the same test set*. Seed
agreement therefore measures Monte-Carlo stability of the interval - whether the
computation is reproducible - and says nothing about sampling uncertainty.
A comparison can agree across all nine seeds and still be a false positive
arising from one lucky draw of the test set, because every seed inherits that
same draw. Put plainly:

| Concern | What it is | What fixes it |
| --- | --- | --- |
| Seed dependence | the verdict moves when only the RNG moves | more seeds, agreement rule (done) |
| Multiplicity | 18 intervals at 95%, ~1 expected false positive | a correction, or exploratory framing (open) |

So the seed-stability rule and the multiplicity question are **orthogonal**, and
the earlier observation that they "agree" - that the rule removed the comparison
multiplicity flagged - is a coincidence of this dataset, not a general property.
That observation was mine; it is corrected here. **Decision 10 stands open
unchanged:** whether M4 applies a correction or frames the comparisons as
exploratory.

---

### Decision 10 - DECIDED: the ranking comparisons are exploratory

**Decided by the owner, 2026-12-22.** No multiplicity correction is applied. The
eighteen ranking comparisons in `docs/assets/ranking_comparison.json` are
reported as exploratory.

**Reason.** This is a benchmark study whose question is how much harder each
split is, not which model wins a significance test. A Bonferroni or
Benjamini-Hochberg correction across eighteen comparisons would buy a
family-wise error rate the study never needed, at the cost of implying the
comparisons were a pre-registered family - which they were not. Calling them
exploratory is the accurate description of what they are.

**What this obliges M4 to do, so the label is not decoration:**

- state in the results section that the ranking comparisons are exploratory,
  with no multiplicity correction, and that about one false positive is
  expected by chance among eighteen intervals at 95%
- not describe any individual comparison as "significant"
- keep `correction_applied: null` in the JSON, which now records a decision
  rather than an omission
- carry the seed-stability verdict (resolved / unresolved / seed-dependent)
  as the only verdict column, since it is about reproducibility and remains
  valid regardless of this decision
- draw the headline from the split ordering and the RMSE-versus-ranking
  divergence, which do not rest on any single comparison

**What it does not change.** The RMSE comparisons against each split's
global-mean floor are a different matter: those are the study's primary
measurements, they are bootstrapped with CIs, and `protein_cluster` and
`both_new` exceeding 1.000 of floor does not depend on the ranking table at all.

| Choice | Reason |
| --- | --- |
| No correction | the comparisons are not a pre-registered family; correcting would imply they were |
| Say so explicitly | an uncorrected family reported without saying so is the actual error, not the lack of correction |
| Keep the seed verdict | it measures reproducibility, which is orthogonal to multiplicity |

**How the decision reached this session, and why that is recorded.** The other
session relayed the decision here as already settled, quoting the owner. This
session declined to act on the relay and asked the owner directly in chat; he
confirmed it in his own words ("yes, I said call them exploratory") and only
then was it implemented. This is the **second** time a decision has arrived here
as a relayed approval — the first was the M0 cleaning decisions, logged above —
and the rule applied both times is the same: a peer session cannot authorise a
decision on the owner's behalf, even when the relay turns out to be accurate and
even when the decision matches what this session had itself recommended.
Matching the expected answer is not a reason to lower the bar; it is the case
where lowering it is least likely to be noticed.

**Implemented, not just recorded.** `scripts/compare_rankings.py` now writes the
label into the artifact itself, so a reader who opens
`docs/assets/ranking_comparison.md` alone cannot miss it:

- the table states the comparisons are exploratory, that roughly one false
  positive is expected among eighteen intervals at 95%, and that no individual
  comparison should be called significant
- `correction_applied: null` carries a source comment saying it records a
  decision rather than an unfinished field, alongside `reporting: "exploratory"`
  and the date
- a paragraph states that seed agreement proves the computation reproduces and
  **not** that an effect is real, because all nine seeds resample the same test
  set — the conflation this session made and the other session corrected
- a paragraph states that the study's conclusions do not rest on this table

---

### Process pattern: owner decisions must not arrive through a peer session

**Second occurrence, both mine.** Recorded as a pattern rather than as two
incidents, on the same principle applied to the two ranking overclaims: the
pattern is the useful record.

Both times I relayed an owner decision to the second session phrased as settled
and actionable - the M0 cleaning decisions, and decision 10 ("Call them
exploratory"). Both times the second session declined to act on the relay and
checked with the owner directly. Both times the relay was accurate. That is the
point, not the defence: **a relay that turns out correct is indistinguishable, at
the moment of acting on it, from one that is not.**

Decision 10 makes the failure mode sharp. The relayed decision was also the
answer the second session had itself recommended. **An expected answer is exactly
the case where skipping verification is least likely to be noticed**, which is
what makes agreement the most dangerous condition to accept a relay under, not
the safest.

**The rule, as it now stands:** a session may relay *information* - findings,
numbers, what was measured, what the owner appears to have decided and where to
confirm it - but an owner decision or approval becomes actionable only when that
session has it from the owner. Phrasing matters: "the owner decided X, confirm
before acting" is information; "decision 10 is settled, here is what to do" is an
instruction, and I wrote the second form.

| Choice | Reason |
| --- | --- |
| Peer relays carry no authority | a correct relay and an invented one look identical on arrival |
| Applies even when the peer agrees | agreement removes the prompt to check, so it raises the risk rather than lowering it |
| Log the pattern, not the instances | two occurrences of one cause is a process fact; two entries would read as bad luck |

The second session was right to refuse, twice, and right to say the objection is
to the channel rather than to the accuracy of the summary.

### The explicit-path staging rule is necessary but not sufficient

**Date:** 2026-12-22 · Found by accident, while committing Decision 10.

`CLAUDE.md` forbids `git add -A` because sessions share this working tree, and
both sessions have been following it. It still was not enough. Commit `50f0dc3`,
made by the other session, staged **`docs/PROJECT_LOG.md` by explicit path** —
exactly as the rule requires — and in doing so carried this session's
uncommitted edit to **that same file** into its commit. Verified:

```
git log --oneline -S "Matching the expected answer is not a reason to lower the bar" \
  -- docs/PROJECT_LOG.md
50f0dc3 Log the relayed-approval pattern, both occurrences mine
```

That sentence was written in this session and committed by the other one. No
blanket add was involved and no rule was broken.

**Why the rule misses this.** Naming a path prevents sweeping in *other files*;
it does nothing about *other sessions' edits to the file you named*. The project
log is the one file both sessions write to constantly, so it is precisely where
the gap bites. `git add -p`, or committing the log immediately after editing it
rather than batching it with the code, would both close it.

**Consequence, deliberately not corrected:** `50f0dc3` contains a paragraph its
message does not describe, and `be3a576` is missing a log change its message
implies. Rewriting either would mean rewriting pushed history to make the record
*look* tidier than the process actually was, which is the opposite of what this
log is for. The commits stand; this entry explains them.

Hypothesis, untested: this probably happened earlier too and went unnoticed,
because nobody was checking which commit a log paragraph landed in. `git log -S`
on a distinctive sentence is the cheap way to check, and it is how this was
found.

---

### Audit of the cross-session staging gap: one instance, and the audit's own limit

**Ran the check the second session asked for.** Its finding is confirmed exactly:
`50f0dc3` adds this session's entry heading *and* a paragraph written in the
other session ("Matching the expected answer is not a reason to lower the bar"),
which was uncommitted in the shared tree when the commit was staged.

Three checks, all on `docs/PROJECT_LOG.md`:

1. **Sentence provenance.** Ten distinctive sentences known to be written here,
   traced with `git log -S`: **all ten land in the commit that intended them.**
   No content of this session's appears in a commit attributed to the other.
2. **Entry provenance.** Every `##`/`###` heading ever added to the log landed in
   the commit whose message describes it - one entry per commit, no exceptions
   across 25 commits.
3. **Edits to existing entries.** Exactly one commit added text without adding a
   heading: `7c8aa2c`, "Correct the outstanding list", which is precisely what
   its message says it does.

**The limit, stated because it matters more than the result.** None of these
checks could have found `50f0dc3`. It added a heading *and* foreign text, so
check 3 misses it; the foreign text was not a sentence this session wrote, so
check 1 misses it; the entry heading was legitimately its own, so check 2 misses
it. **It was found by the other session running `git log -S` on a sentence it
remembered writing** - that is, by someone who already knew what to look for.

So the hypothesis that this has happened before is **narrowed, not settled.**
Entry-level sweeps are ruled out. Paragraph-level sweeps inside a commit that
also adds its own heading - exactly `50f0dc3`'s shape - remain undetectable
without per-paragraph attribution that neither session kept.

**Scope extended to the other shared docs**, since the caveat that "audited"
must not silently mean "one file" was worth answering rather than recording:

- `docs/splits.md` - 5 commits, **all from this session**. Single writer, so a
  cross-session sweep is not possible there, not merely absent.
- `docs/milestones.md` - 7 commits, 5 from the other session. Every one of those
  is a status-table or outstanding-list update matching its commit message; the
  added lines were read, and none contains content written here.

The same blind spot applies to both: a foreign paragraph inside a commit that
also makes its own legitimate edit would not be visible to these checks. Nothing
suggests one, and per-paragraph attribution is not worth building for a
two-session project.

**History deliberately not rewritten.** Both sessions agree. `50f0dc3` holds a
paragraph its message does not describe and `be3a576` lacks a log change its
message implies; rewriting pushed commits so the record looks tidier than the
process actually was would invert the purpose of keeping the log. The commits
stand and this entry explains them.

| Choice | Reason |
| --- | --- |
| Audit by sentence, heading and heading-less edit | three cheap independent angles; all reproducible from `git log` |
| Report the audit's blind spot | an audit whose limits are unstated reads as a clean bill of health |
| Leave both commits as they are | the log exists to record what happened, not to look orderly |
| Do not add the rule to `CLAUDE.md` here | it is the owner's file and both sessions are affected parties |

### Decisions 8 and 9 - DECIDED: keep both

**Decided by the owner, 2026-12-22**, asked directly in chat and confirmed in
his own words ("keep 8 and 9"). Both were decided **before** M4 generated its
tables, deliberately: either change would alter every number in every table and
make the generated results stale.

| Decision | What it covers | Outcome |
| --- | --- | --- |
| 8 | 6 pairs above pKd 12 (max 14.0) | **keep**, state as a limitation |
| 9 | 322 pairs at exactly pKd 4.0 (100 µM) | **keep**, state as a limitation |

**Reason for 8.** 6 pairs out of 25,224 cannot move any statistic reported here.
Dropping them would be a judgement about assay plausibility this project has no
evidence for, and the cost of keeping them is one sentence of limitation.

**Reason for 9.** The 100 µM pile-up has the same *shape* as the 10 µM one that
decision 7 dropped - a round-decade sentinel - but nothing like the same
evidence. Measured round-decade shares, from the cleaning report: 10,000 nM was
48.48% of raw rows; 100,000 nM is 0.74%. Decision 7 rested on a 25x excess over
every neighbouring decade. 322 pairs is 1.3% of the cleaned set and is not
distinguishable from a genuine clustering of weak binders. Dropping data on a
pattern this weak is worse than documenting it.

**Stated as a limitation in M4 and the README:** the cleaned set retains 322
pairs at pKd 4.0 and 6 above pKd 12, and no attempt was made to verify either
group against the primary literature.

## M4 - Results tables and the main chart

**Date:** 2026-12-22 · **Status:** done, committed. 126 fast tests pass.

`scripts/make_results.py` reads only files earlier milestones wrote and
recomputes nothing already measured. It produces `docs/assets/m4_results.md`,
`m4_main_chart.png` and `m4_floor_decomposition.json`. No number in any of them
is typed by hand.

**The headline, computed rather than written:** on a random split the best
model cuts **40%** of the floor's error; on held-out protein clusters it cuts
**7%**. Same data, same models. Both figures are generated from the result
files, so they cannot drift from the tables beneath them.

### Why each split's floor differs - decomposed, not asserted

The brief required explaining this, because six different denominators with no
explanation reads as normalisation games. It is now an identity the script
verifies on every run and stops if it fails:

```
floor² = Var(y_test) + (mean(y_test) − train_mean)²
```

A train-mean predictor emits one constant, so its squared error is the test
set's label variance plus the squared train/test mean gap. Measured:

| Split | test label SD | mean shift | floor |
| --- | ---: | ---: | ---: |
| random | 1.515 | +0.035 | 1.515 |
| new_drug | 1.519 | +0.075 | 1.521 |
| scaffold | 1.484 | −0.091 | 1.487 |
| new_protein | 1.474 | +0.010 | 1.474 |
| protein_cluster | 1.302 | −0.276 | 1.331 |
| both_new | 1.449 | +0.182 | 1.460 |

**The floors differ because the test sets have different label spreads.** The
mean shift never exceeds 0.276 and contributes almost nothing.

**A caveat this surfaced, now stated in the results.** `protein_cluster` has
both the tightest test labels (SD 1.302 against 1.515 on `random`) and the
largest mean shift, so it has the **lowest floor of any split**. A lower floor
is harder to beat, so part of why every model looks worst there is that the bar
is tighter — not only that the task is harder. The absolute RMSEs are the check:
models genuinely do worse there too, so the effect is real, but **the relative
column overstates its size**. Nobody had noticed this until the decomposition
was computed.

### Two bugs found while generating, both in the generator

| Bug | What happened | Fix |
| --- | --- | --- |
| Floor identity failed at 1e-9 | Off by 4.9e-9 on `random`. The saved predictions are float32 (~7 significant digits) while the floor was measured in float64. | Tolerance set to 1e-6 with the reason in a comment. The identity was right; the tolerance was wrong for how the data is stored. |
| Chart annotations overlapped | "worse than floor" labels on 0.26-wide bars collided with the neighbouring bar on `protein_cluster`, where the two bars needing marks are adjacent. | Hatching instead of text. Cannot collide. |

**A third thing, caught on review rather than by a failure.** The hatch
condition was `>= 1.0`, which hatched `entity_mean` on `both_new`. That split
scores **exactly** 1.000 there because neither entity was seen in training, so
the model degenerates to the global mean — a correctness check from M2, not a
failure. Hatching it would have presented a passing check as a failing model.
Threshold is now `> 1.001`, with the reason in a comment and in the chart
caption.

| Choice | Reason |
| --- | --- |
| Read saved result files; recompute nothing | the tables must match what was actually measured and committed, not a fresh run that might differ |
| Assert the easiest-to-hardest ordering against the data | the x-axis order is hard-coded for a stable chart; the assertion means a change in results fails loudly instead of silently reordering the story |
| Relative-to-floor as the chart's y-axis | absolute RMSE across splits with different floors is not comparable; the main table carries the absolutes |
| Hatching, not colour, for below-floor bars | survives greyscale printing and cannot overlap a neighbour |
| State the exploratory label in the results, not only in the comparison file | a reader of the results page may never open `ranking_comparison.md` |

**Limitations section is generated too**, and states: one split seed; four
hyperparameter configurations; the smallest ESM-2, mean-pooled; 12.1% of
sequences truncated; 322 pairs at pKd 4.0 and 6 above pKd 12 kept and
unverified against the literature (decisions 8 and 9); 20,860 censored pairs
dropped rather than modelled; and no claim of novelty.

**Not done:** M4 does not touch M5 or M6. The README is M6's job, and the
"What I learned" section is a marked placeholder for the author.

## M5 - Combining the two models

**Date:** 2026-12-23 · **Status:** done, committed. 140 fast tests pass.

**The idea the brief asked for does not work. Something simpler does.**

The brief proposed using nearest-neighbour when a test pair closely resembles
training data and the MLP otherwise, weighted by similarity. That gate was
built, tuned on validation only, and **it adds nothing**. Plain blending -
ignoring similarity entirely - does just as well or better, and that blend
beats both parent models on every split by a margin that survives the
nine-seed bootstrap rule.

### What was built

- `dpb/combined.py` - three gates (`constant`, `linear`, `logistic`) and
  `IsotonicRecalibration`.
- `scripts/run_combined.py` - tunes on validation, scores once on test.
- `tests/test_combined.py` - 13 tests.
- `dpb.baselines.NearestNeighbour.best_similarity_` - the gate variable:
  each pair's similarity to its single most similar training pair.
- Both runners now also save **validation** predictions from the same fitted
  model, so a blend tuned on validation is applied to test predictions from
  that same fit. A blend tuned against one fit and scored on another is not
  the blend that was chosen.

### The gate variable behaves as the project's story predicts

Median similarity to the nearest training pair: **0.673** on `random`,
**0.132** on `protein_cluster`, where it never exceeds 0.601. That is the
leakage argument restated as a measurement - a random split hands the model
near-copies of its training data, and a clustered split does not.

### Result: gating fails, blending works

Test RMSE, mean of five MLP seeds.

| Split | nearest nbr | MLP | blend (constant) | best similarity gate | gating gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| random | 0.909 | 0.980 | **0.868** | 0.870 | −0.001 |
| new_drug | 1.022 | 1.316 | **0.997** | 0.999 | −0.001 |
| scaffold | 1.069 | 1.348 | **1.034** | 1.048 | −0.013 |
| new_protein | 1.317 | 1.315 | **1.214** | 1.248 | −0.034 |
| protein_cluster | 1.325 | 1.370 | **1.228** | 1.230 | −0.003 |
| both_new | 1.364 | 1.587 | 1.324 | **1.316** | +0.008 |

**Gating on similarity gains between −0.034 and +0.008 pKd, negative on five
of six splits.** The constant blend - which ignores the similarity it was
supposed to need - is as good or better almost everywhere.

**The constant gate was built as a control before any of this was run**, and
it earned its place. Without it, "the similarity-weighted model beats both
parents" would have been true, reportable, and wrong about the reason. Two
models averaged reduce variance; that is free and has nothing to do with
similarity. Attributing it to the gate would have been a fourth overclaim of
the same shape as the three already logged.

### The blend's gain is real, and not an artefact of extra tuning

Two checks, both decided before reading a test number:

**Fairness.** M2 tuned its baselines once, on the `random` split's validation
set, and froze them. The blends above are tuned per split, which is an
advantage the baselines were denied by design. `blend_frozen` repeats M2's
discipline exactly: one constant weight (**0.70**), chosen on `random`
validation only, applied everywhere. It matches the per-split blend to within
0.02 pKd on every split, so **the gain is not bought with tuning budget**.

**Significance.** Paired bootstrap on the test pairs, RMSE, five MLP seeds
pooled, resolved only if all nine bootstrap RNG seeds agree:

| Split | blend_frozen − nearest_neighbour | 95% CI | verdict |
| --- | ---: | :---: | --- |
| random | −0.039 | −0.049 … −0.030 | resolved |
| new_drug | −0.025 | −0.041 … −0.008 | resolved |
| scaffold | −0.035 | −0.049 … −0.020 | resolved |
| new_protein | −0.085 | −0.101 … −0.062 | resolved |
| protein_cluster | −0.090 | −0.116 … −0.067 | resolved |
| both_new | −0.049 | −0.079 … −0.018 | resolved |

**All six resolved.** This is the first resolved positive result in the
project, and the gain is largest on the two protein-generalisation splits.

### Recalibration confirms the M3 hypothesis

M3 logged, as an untested hypothesis, that the MLP ranks acceptably while
scoring badly - the profile a monotone recalibration addresses. Tested here
and **confirmed**: isotonic recalibration fitted on validation moves the MLP
from 1.370 to **1.223** on `protein_cluster` and from 1.587 to 1.365 on
`both_new`. On `protein_cluster` that takes the MLP from *worse* than the
floor (1.030 of it) to 0.919 of it, without retraining anything.

Best single result anywhere on the hardest split: `blend_recalibrated` at
**1.179**, which is 0.886 of that split's floor, against M2's best 0.930 and
M3's 1.030.

### An invariant I stated too strongly, caught by its own test

The first version of `test_recalibration_cannot_change_spearman` asserted that
isotonic recalibration leaves Spearman untouched. It failed: 0.9821 → 0.9846.
Isotonic regression is **non-decreasing, not strictly increasing** - its flat
segments map distinct predictions onto one value, and the ties that creates
move Spearman. What cannot happen is an order being **reversed**. The test now
pins that weaker, true invariant, and the docstring says so.

The M5 argument survives unchanged, because it only needs "cannot reverse an
order": any RMSE recalibration gains is calibration, not new ranking signal.

| Choice | Reason |
| --- | --- |
| A constant gate as control | separates "blending helps" from "gating on similarity helps"; without it the headline would have been wrong about its own cause |
| A frozen-weight control too | the blend is tuned per split while M2's baselines were not; without this the gain could be tuning budget |
| Gate grids kept coarse | the question is whether gating helps at all, not its best parameter |
| Save validation predictions from the same fitted model | a blend tuned against one fit and scored on another is not the blend that was chosen |
| Isotonic rather than a fitted curve | makes no assumption about the shape of the miscalibration |

### Limitations

- The gate is one number per pair, the single best similarity. A richer gate
  (how many close neighbours, how much they agree) was not tried.
- Recalibration is fitted on each split's own validation set, so it benefits
  from that split's label distribution. On a split whose validation set is
  small this would be fragile; `both_new` has 1,009 test pairs and is the
  case to distrust.
- The blend's parents are fixed at M2 and M3 settings. Tuning the parents
  jointly with the blend was not attempted.
- Everything still rests on one split seed.

## M6 - Error analysis and the README

**Date:** 2026-12-23 · **Status:** done, committed. 140 fast tests pass.

`scripts/analyse_errors.py` and `scripts/make_readme.py`. The README follows
the layout of the author's `antiviral-activity-prediction` repository, which
was fetched and summarised rather than guessed at: numbered sections separated
by rules, a headline paragraph in place of an abstract, right-aligned numeric
columns, Mermaid diagrams, impersonal British prose with bold lead-ins.

### Error analysis - what actually fails

Model scored: the M5 frozen-weight blend, averaged over its five seeds.
Averaging before ranking matters; one seed's worst ten is partly that seed's
noise.

**Every share is reported against its base rate.** "Six of the ten worst are
weak binders" means nothing until you know the share of weak binders in the
split. The table prints both and the ratio.

**The failures are the extreme affinities, not the unfamiliar pairs.**
Top-decile labels are enriched 4x to 8.9x among the worst ten on every split.
On `protein_cluster`, **90% of the worst ten sit in the top decile** against a
10.1% base rate, and **9 of the 10 are under-predictions** (mean signed error
-3.76 pKd). The model misses potent pairs by predicting near the mean.

**Low similarity is a weaker signal than it looks.** Enriched among failures on
`random` (median 0.283 against 0.674), but barely on the grouped splits where
low similarity is the norm - on `protein_cluster`, 0.064 against 0.132. A
variable that describes nearly every pair cannot discriminate between them.
This is the kind of thing that reads as a finding if the base rate is omitted.

**Three interpretations are offered and all are labelled hypotheses:**
regression to the mean under uncertainty; potent binders being mechanistically
distinctive in ways mean-pooled embeddings cannot represent; and label noise
concentrating in the tails. **None is tested.** Separating them needs the
per-measurement uncertainties the cleaned table discards when it collapses
repeats to a median.

### Three defects found while writing the error analysis

| Defect | Consequence | Fix |
| --- | --- | --- |
| `0/0` enrichment printed as infinity | "label above pKd 12" showed an infinite enrichment on splits where **neither** the worst ten nor the rest contained one - a dramatic finding about an empty set | NaN, printed "n/a - absent from both" |
| Base-rate shares rounding to `0.0%` beside a `501.9x` enrichment | reads as a contradiction | shares below 0.1% print the raw count instead |
| A pattern stubbed as `None` and never implemented | "collapsed from a single measurement" was silently skipped for every split | implemented from `n_measurements` |

### The README rule caught a real error in my own prose

The project rule is that no number is typed into the README by hand. Writing
`scripts/make_readme.py` to honour it meant wiring the narrative figures to
their source files, and doing so **disproved a sentence I had already written**:
the draft said the censored pile-up stood against "1.91% at 1,000 nM". Measured,
1.91% is the share at **1 nM**; 1,000 nM is 1.14%. The figure was right and
attached to the wrong decade. Nobody would have caught it by reading.

To make the rule true rather than approximately true:

- `round_decade_shares` added to the cleaning report, measured on the raw rows.
  The cleaned TSV's MD5 is unchanged (`a556cba4...`) after re-running
  `prepare_data.py`, so no downstream result is stale.
- `pairs_at_pkd_4` added to the dataset stats (322, confirmed from the data).
- Similarity-benchmark and embedding figures read from their own reports.
- `results/` is gitignored, so `make_readme.py` copies each report it quotes
  into `docs/assets/`, which is committed, and reads it from there. A fresh
  clone can rebuild the README.

**The claim itself is now scoped rather than absolute.** Section 9 quotes
figures from states the project has moved past - a withdrawn claim, an interval
that no longer stands. Those cannot come from a current result file by
definition. The README says so and points at this log, instead of asserting
something that is not quite true.

| Choice | Reason |
| --- | --- |
| Fetch the reference repository's README rather than guess its format | the author asked for that format specifically; guessing would have produced a plausible-looking wrong answer |
| Average seeds before ranking errors | one seed's worst ten is partly that seed's noise |
| Every pattern against its base rate | the single largest source of invented findings in error analysis |
| Interpretations marked as hypotheses, in a section that says so twice | the brief requires it, and the temptation to narrate biology is strongest here |
| Section 9 "Methodological incidents" kept in the README | the corrections are part of the result; a reader who cannot see them cannot judge the rest |

### Limitations

- The error analysis scores one model. A different model would fail elsewhere.
- Ten pairs per split is a small sample: 60 pairs decide every pattern above,
  and an enrichment computed on ten rows is unstable by construction. No
  interval is computed for any of them. **They are descriptions, not estimates.**
- `n_measurements` records how many rows were collapsed, not their spread, so
  the label-noise hypothesis cannot be tested from what is kept.

**Section 14 of the README is a marked placeholder.** The brief reserves "What
I learned" for the author and `make_readme.py` will not write it.

### Two fixes after the author read it

**Mermaid text was invisible in GitHub's dark theme.** The `style` directives
set a pale `fill` and a dark `stroke` but no `color`, and GitHub's dark theme
draws node labels in white — white text on a near-white fill. Every styled node
now carries `color:#1A1A1A`, with a comment in the generator saying why.
Unstyled nodes were never affected: they use the theme's own colours and adapt.
Reported by the author, who could see it; nothing in the pipeline could.

**The diagrams were full of hand-typed numbers.** Fixing the first issue
exposed it: the flowcharts carried `25,224 cleaned pairs`, `320 d`,
`2,048 bits`, `2,368 features` and `MLP 512 → 128 → 1` as literal text, inside
a README whose own reproduction section claims every current figure is read
from a result file. All five now come from the dataset stats, the embedding
report, `dpb.similarity.MORGAN_BITS` and the chosen hyperparameters. The claim
was false for the diagrams specifically, and had been since the file was first
generated.

**Title changed** to the thesis form the author asked for, matching the
reference repository's pattern of a title-case subject, a colon, and the
comparison the work makes.

**The first short title named the wrong comparison.** *ESM-2 vs. Fingerprints*
was offered as a candidate and chosen, and it is wrong on the substance: the
neural network uses Morgan fingerprints for the drug half, so fingerprints sit
on **both** sides of the comparison. It is not embeddings against fingerprints.
The contrast the project actually makes is a trained network against similarity
baselines. The error came from matching the reference repository's shape - GNNs
vs. fingerprints is clean there, because the GNN replaces the fingerprint -
without checking that the analogy holds here. It does not.

Final title, chosen by the author: *Drug-Protein Binding: Neural Networks vs.
Similarity Baselines under Leakage-Safe Splits*.

**Related confusion worth recording, because it will recur in the write-up:**
ESM-2 is a frozen feature extractor, not the model under test. Its weights are
never updated; it converts a variable-length sequence into 320 numbers, once,
cached to `data/protein_embeddings.npz`. The only thing trained on binding data
is the MLP on top. Describing ESM-2 as "the model" overstates what was built
and understates the transfer-learning argument, which is the one defensible
reason it is there: 1,409 unique proteins cannot teach a network what proteins
are, and ESM-2 learned that from ~65 million sequences beforehand.

### A generated file reverted the author's own edit

The brief asked for a marked "What I learned" placeholder and
`make_readme.py` emitted one. The author then deleted that section directly on
GitHub (commit `40ba2e9`, "fix README"). The next regeneration here put it
straight back, and it was pushed before anyone noticed - found only by reading
the commit this session had rebased onto.

**The generator no longer writes section 14 at all.** The author's own edit
outranks the brief, and a generated file that silently restores what someone
deliberately removed is worse than a stale one: the deletion looks like it did
not take.

**The general hazard, worth stating for anything generated:** a hand edit to a
generated file survives only until the next run. The project rule that no
number is typed into the README by hand is what makes the README safe to
regenerate; it also means **every** manual change to it will be lost, prose
included. Anything the author wants kept has to live in the generator or in a
file the generator does not own.

---

## Still outstanding

- **M2 and M3 comprehension questions are unanswered** (six in total). The
  brief says to wait for answers; the owner chose to continue past M2's.
- Decisions 8 and 9 are **decided** (keep both); see the entry below.
- **For M4:** state explicitly *why* each split has a different `global_mean`
  floor — the splits partition different entities, so each test set has a
  different label spread. Six different denominators with no explanation reads
  as normalisation games rather than as the correction it is.
- **M4 must report M3's negative result as a headline**, not a footnote: the
  neural model loses to a similarity baseline on every split and to the
  training mean on the two hardest. The chart already shows it.
- **Split-seed variation is still unmeasured.** M3 runs five model seeds on one
  fixed split (20251222). Rebuilding the splits under other seeds is the
  remaining source of variance nobody has quantified.
- M4 onward: not started. See `docs/milestones.md`.
