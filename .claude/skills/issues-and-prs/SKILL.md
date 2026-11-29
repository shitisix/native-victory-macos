---
name: issues-and-prs
description: File an issue, comment a result on one, or open a pull request in this repository. Use when a run, a test or an oracle result should be reported, when a change is ready for review, or when asked to "open an issue", "report this", "send a PR".
---

# Issues and pull requests

Only with your owner's go-ahead for the outward step (AGENTS.md hard rule 4). Everything below is what to prepare.

## Report a result (issue or comment)

1. Make the evidence safe: `scripts/report.sh <victory.log> [--profile <dir>]`. Paste its output, never the log.
   If it exits 2, it found something unsafe: fix the input, do not edit its output by hand to get around it.
2. Find the issue first: `gh issue list --state all --search "<hash or address or symptom>"`. The pinned tracking
   issue lists every open problem by priority. A result about an existing issue is a **comment** on it.
3. New problem: one problem per issue, through a form (`gh issue create --template <form>` or the web form):
   visual defect, crash, measurement, idea. Do not set priority labels; maintainers do.
4. Say what you measured and what you suspect, each marked. Numbers with configuration and where measured.

## Open a pull request

1. Branch from `main`, one topic, about 400 changed lines at most (tests and docs excluded). Larger: issue + design
   note first, then a series of pull requests that each build and pass.
2. New behaviour behind a `VICTORY_*` switch, default off, documented in `docs/native-host.md`.
3. Before pushing: `scripts/guard.sh --range origin/main..HEAD` clean; the unit tests of the crates you touched pass.
4. Body = the template: `Fixes #n` / `Part of #n`, What, Why, How tested (commands and numbers, and what was not
   tested), Risks and switch. Open as a **draft**; mark ready only when the checklist is done.
5. CI does not start by itself. A maintainer adds the `ci-approved` label (again after each new push). Do not ask for
   it before the checklist is done; do not try to trigger CI another way.
6. Answer review with new commits; no force-push after review starts. The merge is a squash: the title is the commit
   title (imperative, under 72 characters).

## After a merge

Comment the result on the issue, tick its box in the pinned tracking issue, and close the issue only if the
evidence shows it is fixed (number, configuration, where measured).
