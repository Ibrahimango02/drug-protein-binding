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

## Why `both_new` discards pairs

Drugs and proteins are bucketed independently, so a pair survives only if its
drug and its protein land in the same bucket. A pair joining a *training* drug to
a *test* protein belongs to neither set and must be thrown away. The count is
reported, never hidden (`Split.dropped`, `Split.kept_fraction`).

## MMseqs2 was not used

Split (f) should cluster proteins by true sequence alignment, with MMseqs2.
MMseqs2 does not install easily on this machine: absent from PATH, no
conda/mamba, and no PyPI package (upstream ships Linux/macOS binaries only).

**Split (f) therefore uses a documented approximation:** greedy incremental
clustering on 3-mer Jaccard similarity, threshold 0.5. See
`dpb/protein_clusters.py` for the full limitations. In short, it has no gaps, no
substitution matrix, is order-blind, and **its threshold is not calibrated to
percent sequence identity** - a 0.5 Jaccard score does not mean 50% identity.

Direction of the error matters more than its size. This clusters more loosely
than MMseqs2 would, so some related proteins stay in separate clusters and some
leakage survives. Any leakage it fails to remove makes the "new protein" results
look **better** than the truth, never worse. Every reported number from split (f)
carries that caveat.

WSL is installed on this machine, so a real MMseqs2 run is possible later. It was
not done because it would make reproducing this repo considerably heavier.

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

`pytest` - 63 tests, about 0.2 s, no download required.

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
