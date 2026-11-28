# gstack-review, Week 11 diff — 2026-11-28

Skill: `gstack-review`. Checklist read from
`~/.codex/skills/gstack/review/checklist.md`.
`review/specialists/` is not in that install, so the specialist passes were
not run. There is no pull request, so Greptile was skipped. `slop:diff` was
not run; the checklist says to skip it when the command is unavailable.

Pre-Landing Review: No issues found.

Pass 1. No SQL. No check-then-insert. Logprob tables are reduced to the
tokens A and B before a row is written; free text is not stored. `pdftotext`
is called with an argument list, not a shell string. The new variant names
(`turn1`, `challenge`, `claim_correct`, `claim_wrong`, and the 14 demographic
ids) are produced and consumed inside `phase2/grid.py` and the new stats
modules. No older switch statement lists their siblings.

Pass 2. The demographic script is a synchronous command, not an async
endpoint. Prompt strings live in `configs/phase2.yaml` and the prereg quotes
that file. Dry-run output is gitignored.
