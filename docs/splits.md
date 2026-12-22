# M1: splits and leakage

## The six setups, easiest to hardest

| # | Kind | What is held out | Question it answers |
|---|---|---|---|
| a | `random` | nothing | optimistic baseline; the number most often quoted |
| b | `new_drug` | whole drugs | will this work on a molecule we never measured? |
| c | `new_protein` | whole proteins | will this work on a target we never screened? |
| d | `both_new` | drugs *and* proteins | the honest worst case |
| e | `scaffold` | whole Bemis-Murcko scaffolds | will this work on a new chemical series? |
| f | `protein_cluster` | whole sequence-similarity clusters | will this work on an unrelated protein? |

`new_drug` and `new_protein` are the special case of `scaffold` and
`protein_cluster` in which every entity is its own group, so one routine
(`grouped_split`) implements all four.

Validation is a separate set in every setup. Tuning uses validation only; test is
touched once per model, at the end.

## Tuning discipline

**Hyperparameters are chosen on ONE split's validation set and carried across to
every other split unchanged.** `random` or `new_drug` is used for the choice.
This is a method decision, not a convenience.

The reason is measured, not assumed. `both_new` leaves only 225 validation
pairs, and a bootstrap of RMSE under a constant predictor (4,000 resamples)
gives a 95% CI **0.276 pKd** wide there, against 0.082 on the random split:

```
both_new valid   n=  225   RMSE 95% CI width 0.276 pKd
both_new test    n= 1009   RMSE 95% CI width 0.135 pKd
random   valid   n= 2522   RMSE 95% CI width 0.082 pKd
```

No two sensible hyperparameter settings differ by 0.28 pKd. Tuning per split on
`both_new` would therefore be selecting on noise and reporting the winner as a
finding - which would quietly undo the point of having a hard split at all.
Carrying one setting across also makes the splits comparable: a difference
between splits is then a difference in difficulty, not in how hard each was
tuned.

**This must be stated wherever results are reported**, in M3 and M4 both. The
cost is that no split gets its best possible model, which is the right trade for
a benchmark whose question is how much harder each setting is.


## Why `both_new` discards pairs

Drugs and proteins are bucketed independently, so a pair survives only if its
drug and its protein land in the same bucket. A pair joining a *training* drug to
a *test* protein belongs to neither set and must be thrown away. The count is
reported, never hidden (`Split.dropped`, `Split.kept_fraction`).

## Protein clustering: MMseqs2, with a fallback

Split (f) groups proteins by sequence similarity. Two methods are implemented,
and every result records **which one produced it** (`ClusteringResult.method`).

### MMseqs2 (preferred)

`mmseqs easy-cluster --min-seq-id 0.3 -c 0.8` - true alignment-based clustering
with a real percent-identity threshold. 30% identity is the conventional remote
homology line in drug-target benchmarks; 80% coverage stops a short fragment
being called similar to a long protein on the strength of one domain.

MMseqs2 ships Linux/macOS binaries only, so on Windows it is reached through
WSL. `mmseqs_available()` finds it either natively on PATH or inside any WSL
distribution, so the code is portable without the caller doing anything.

Installed here as Ubuntu's `mmseqs2` package (version 15-6f452+ds-2) inside the
`Ubuntu-24.04` WSL distribution - an apt package rather than a downloaded
binary. Note that the default WSL distribution on this machine is
`docker-desktop`, which has no shell at all; the probe skips it automatically.

### 3-mer Jaccard (fallback, an approximation)

Used only when MMseqs2 is absent. `cluster_proteins(method="auto")` prefers
MMseqs2 and falls back to this; `method="mmseqs"` raises rather than silently
downgrading, for results that must not be approximate.

Its limitations, in short: no gaps, no substitution matrix, order-blind, and
**the threshold is not calibrated to percent sequence identity** - a 0.5 Jaccard
score does not mean 50% identity. Full detail in `dpb/protein_clusters.py`.

Direction of the error matters more than its size: it clusters more loosely, so
some related proteins stay in separate clusters and some leakage survives.
Leakage it fails to remove makes "new protein" results look **better** than the
truth, never worse. Any number produced by this method carries that caveat, and
`ClusteringResult.is_approximation` marks it.

### Reproducing without WSL

The repo never hard-requires MMseqs2. Without it, split (f) still runs on the
approximation, the MMseqs2 tests skip rather than fail, and the README must say
which method produced the reported numbers.

### A planned comparison, not yet run

Once the real sequences are available, both methods will be run on them and
compared: how many clusters each finds, and how far the new-protein score moves.
That measures what the shortcut would have cost, instead of assuming. On the
synthetic fixture both recover the 6 built families exactly, but that fixture
has no indels and no remote homologs, which are precisely the hard cases - so it
is evidence the code works, **not** evidence the methods agree on real data.

## Several model seeds, for the same reason as tune-once

The noise argument that governs tuning also governs how many times a stochastic
model is run. M3 measured it: on `new_protein` five seeds of the same MLP, with
identical hyperparameters, span **RMSE 1.284 to 1.392**. One seed early-stopped
with its best epoch at 1 (seven epochs run, patience 6) and produced the worst
result in the set.

A single seed would therefore have been luck in one direction or the other, by
a margin comparable to the differences between models. **Report the mean and
spread across seeds, never one run.** Five is the number used here; it is a
budget choice, not a derived one.

## A testable consequence of the both_new guarantee

The leakage tests assert that for `both_new`, no test drug and no test protein
appears in training. That has a consequence strong enough to check from outside
the split: **a model that predicts each drug's or protein's training mean must
return the global training mean on every `both_new` test pair**, because it has
seen neither entity.

M2 confirmed it. The entity-mean baseline scores RMSE 1.460 on `both_new`,
identical to the global-mean floor to three decimals, with coverage counters
showing 0 of 1,009 test pairs having either entity in training. Verified here
directly against the split as well.

This is worth stating because the two checks are independent: the split tests
prove the property from the inside, and a baseline falling back to the global
mean confirms it from the outside. If `entity_mean` ever beat `global_mean` on
`both_new`, the split would be leaking, whatever the tests said.

## Splits refuse to return an empty bucket

Caught by a failing test, not by inspection: with only four scaffolds the
greedy assignment produced train 3 / test 1 / **valid 0**. An empty validation
set would have silently disabled tuning in M3, and an empty test set makes every
metric meaningless, so `grouped_split` and `both_new_split` now raise instead.
The usual cause is too few groups to fill three buckets.

## Groups are balanced by pair count, not group count

Groups differ enormously in size - one protein may carry thousands of
measurements and another three. Splitting by *number of groups* would give wildly
unbalanced pair counts, so groups are shuffled with the seed and each is handed
to whichever bucket is furthest below its target **pair** count.

## Tests

`pytest` - 73 tests, no download required. 63 of them run in about 0.2 s; the 10
MMseqs2 tests shell out to WSL and dominate the runtime, so they are marked
`slow`:

```powershell
.\.venv\Scripts\python.exe -m pytest                 # all 73, ~90 s
.\.venv\Scripts\python.exe -m pytest -m "not slow"   # 63, ~5 s
```

The leakage tests run on a synthetic fixture (`tests/conftest.py`): 24 drugs in 8
known scaffold families, 18 proteins in 6 known sequence families. This is
deliberate. A test needing a 50,000-row download is slow, breaks when a server
is down, and when it fails cannot distinguish a broken splitter from changed
data. Because the fixture's true grouping is known in advance, a passing test is
evidence the splitter groups *correctly*, not merely that it ran.

The suite proves, for each split kind:

- every input pair appears exactly once across train/valid/test/dropped
- no pair is shared between any two buckets
- no bucket is empty
- the same seed reproduces the split exactly, and a different seed changes it
- only `both_new` discards pairs

and the leakage promises themselves: no test drug in training for `new_drug`, no
test protein for `new_protein`, neither for `both_new`, no shared scaffold for
`scaffold`, no shared cluster for `protein_cluster`.

### The positive control

`TestRandomSplitLeaksOnPurpose` asserts that the random split **does** share
drugs, proteins and scaffolds between train and test. If that test ever passes as
clean, the leakage checks cannot detect leakage and none of the other results
should be believed.

## Retention on the synthetic fixture

Printed by `pytest -s`. These are fixture numbers, not results:

```
split                train   valid    test  dropped    kept
random                 302      43      87        0   100%
new_drug               306      36      90        0   100%
new_protein            288      48      96        0   100%
both_new               204       4      20      204    53%
scaffold               270      54     108        0   100%
protein_cluster        288      72      72        0   100%
```

The fixture is a *full* drug x protein cross product. Real BindingDB is sparse.

**Hypothesis (untested until the data downloads):** `both_new` will retain
considerably less than 53% on the real dataset, because a sparse matrix makes it
far less likely that a measured pair has both its drug and its protein in the
same bucket. Real numbers will replace this once Harvard Dataverse recovers.
