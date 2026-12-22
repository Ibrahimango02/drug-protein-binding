# Working rules for this repo

Read `docs/milestones.md` (the plan and current status) before starting work.
Read the relevant part of `docs/PROJECT_LOG.md` before touching an area someone
else already worked on. Do not read either in full unless you need to.

## The project log is mandatory

`docs/PROJECT_LOG.md` is the running record the final README will be distilled
from. **Update it in the same commit as the work it describes**, not afterwards
and not at the end of the project. A milestone is not finished until its log
entry exists.

Each entry carries: what was done, **why** each non-obvious choice was made
(a `Choice | Reason` table), what it produced, and anything that should be
stated as a limitation. Match the format of the entries already there.

Write down, specifically:

- decisions and the reasoning behind them, when they are made
- bugs found, especially ones that failed *silently*
- hypotheses that were tested and **disproved** — these are the most valuable
  entries and the easiest to lose
- anything not done, not verified, or approximated

**Numbers in the log are measured, never estimated.** Record the command or
file they came from. Label a guess a hypothesis.

## Ground rules

- **Never invent numbers, results, citations or biological explanations.**
- **Stop and ask when something fails or looks wrong** — a download, a package,
  a result that looks too good. Do not work around it silently.
- This is a benchmark study, **not new research. Claim no novelty anywhere.**
- Tutor as well as coder: explain the idea at the start of a milestone, ask
  comprehension questions at the end and wait for answers.
- **No numbers typed into the README by hand.** Scripts generate tables and
  charts from saved result files.
- **Never commit datasets.** `data/` is gitignored.
- Fixed seeds, pinned versions, every step under ~30 minutes of CPU compute.
- **No docking or structure-based work** unless explicitly requested.
- Do not add Claude or any AI tool as a co-author, contributor or attribution
  in commits, pull requests or files.

## Practical

- Environment: Python 3.12 `.venv`. See `docs/setup.md` for the `--no-deps`
  install and why 3.12.
- Fast test loop: `.\.venv\Scripts\python.exe -m pytest -m "not slow"`.
  The `slow` tests shell out to MMseqs2 via WSL.
- Several sessions may share this folder. Check `docs/milestones.md` for who
  owns what, and avoid editing files another session is working in.
- **Stage files explicitly; do not `git add -A` or `git add .`** Because sessions
  share this working tree, a blanket add sweeps another session's half-written
  files into your commit. This has happened once. Name the paths you changed, and
  read `git status` before committing.
- **Always pass `encoding="utf-8"` when reading or writing files.** This machine's
  locale encoding is cp1252, and Python's `read_text()` / `write_text()` and
  PowerShell's `Set-Content` / `Out-File` default to it. Writing an em dash or a
  middot without the argument puts a raw Windows-1252 byte into a UTF-8 file,
  leaving it in mixed encoding - it stops being valid text and some editing tools
  will refuse it outright. This has happened once already; see the project log.
