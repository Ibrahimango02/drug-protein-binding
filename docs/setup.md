# Environment setup

CPU only. No GPU is used anywhere in this project.

## Quick start

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps PyTDC==1.1.15
.\.venv\Scripts\python.exe scripts\download_data.py
```

## Verified versions

Recorded from the working environment, not copied from documentation.

| Package | Version |
|---|---|
| Python | 3.12 |
| PyTDC | 1.1.15 |
| torch | 2.16.0+cpu |
| rdkit | 2026.9.3 |
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| scikit-learn | 1.5.2 |
| scipy | 1.13.1 |
| matplotlib | 3.9.2 |

## Why Python 3.12 and not 3.13

PyTDC 1.1.15 requires `numpy>=1.26.4,<2.0.0`. numpy 1.26.4 publishes no wheel
for Python 3.13, so pip tries to compile it from source, which needs a C
compiler. On Python 3.12 the wheel exists and installs in seconds.

## Why PyTDC is installed with `--no-deps`

PyTDC 1.1.15 hard-pins `cellxgene-census==1.15.0`, a single-cell genomics
package whose every release caps at `python <3.12`. It also requires
`tiledbsoma`, a C++ package with no Windows/py3.12 wheel. Neither has anything
to do with drug-target interaction data.

Installing normally makes pip backtrack through older PyTDC releases looking for
a satisfiable set, which surfaces as confusing errors about unrelated packages
(`scikit-learn`, `numpy`) that are in fact already installed and acceptable.

So PyTDC goes in with `--no-deps`, and `requirements.txt` lists the subset of its
dependencies that the dataset download path actually imports.

Consequence: `import tdc.multi_pred` fails, because that package's `__init__`
eagerly imports the single-cell modules. We call TDC's downloader directly
(`tdc.utils.load.download_wrapper`) instead. Same code path, same source file,
same dataset.

An alternative is a Python 3.11 environment, where the full dependency set does
resolve. It was rejected because it pulls roughly 2 GB of packages
(`transformers`, `datasets`, `accelerate`, `tiledbsoma`) that this project never
calls.

## Known dependency warnings

These are expected and safe:

```
pytdc 1.1.15 requires rdkit<2024.3.1, but you have rdkit 2026.9.3
pytdc 1.1.15 requires tiledbsoma, transformers, ... which is not installed
```

We call RDKit ourselves for fingerprints and Bemis-Murcko scaffolds and never go
through TDC's RDKit helpers, so a current RDKit is preferable.

## Data download

`scripts/download_data.py` validates its own output. This matters: TDC does not
check HTTP responses, so when Harvard Dataverse fails it writes the error page to
disk as the dataset and reports success. We observed exactly that - a 132-byte
`504 Gateway Time-out` HTML page saved as `bindingdb_kd.tab`, with the progress
bar showing 100%.

If the download fails, check whether Dataverse is up before changing any code:

```powershell
curl.exe -o NUL -w "%{http_code}" -L https://dataverse.harvard.edu/api/info/version
```

`200` means healthy. `504` means the Dataverse API is down and the only correct
action is to wait and retry.

## MMseqs2 (optional, for split (f))

Real alignment-based protein clustering. Optional: without it the splits still
run on the documented 3-mer approximation and the MMseqs2 tests skip.

Linux/macOS:

```bash
sudo apt-get install mmseqs2     # or: brew install mmseqs2
```

Windows, through WSL:

```powershell
wsl -d Ubuntu-24.04 -u root -e bash -lc "apt-get update && apt-get install -y mmseqs2"
```

Verified here: `mmseqs2 15-6f452+ds-2` at `/usr/bin/mmseqs` in `Ubuntu-24.04`.
The code finds it automatically, on PATH or in any WSL distribution. Note the
default WSL distribution on this machine is `docker-desktop`, which has no
shell; the probe skips it.

## ESM-2 protein embeddings (M3)

`fair-esm` is pinned in `requirements.txt` and installs from PyPI like anything
else. The model **weights** are not in the package: `esm2_t6_8M_UR50D` (~31 MB)
and its contact-regression head download on first use from
`dl.fbaipublicfiles.com` and cache under `~/.cache/torch/hub/checkpoints`.

So the first run of `scripts/embed_proteins.py` needs network access; later runs
do not, and nothing else in M3 does, because the embeddings are cached to
`data/protein_embeddings.npz`.

```powershell
.\.venv\Scripts\python.exe scripts\embed_proteins.py
```

Verified here: 1,409 sequences in 7.3 minutes on 10 CPU threads. Chosen over
`transformers`, which would pull tokenizers, safetensors and accelerate to run
a model we call in one line.
