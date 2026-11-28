# AGENTS.md

How an AI coding agent (or a human) works in this repo. Read this before starting any issue.

## Project in one paragraph

**flask-pong-rl** is a tabular Q-learning agent that learns an original pong-style game against a
scripted bot. Everything is pure Python + NumPy: no GPU, no data files. Python owns all game state.
Training runs headless (CLI and CI). Flask is only a viewing/control layer: frames go to the browser
over Server-Sent Events as JSON, and the JavaScript only draws on a canvas.

## Setup (once per clone)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Linux/macOS: .venv/bin/python
.venv/Scripts/pre-commit install                  # installs pre-commit + commit-msg hooks
```

## Workflow for each issue

1. **Read the issue.** `gh issue view <N>`. If anything is ambiguous, ask before coding.
2. **Post a commit plan** of 2–4 commits as an issue comment before writing code:
   ```bash
   gh issue comment <N> --body-file plan.md
   ```
   Each line is the exact Conventional Commit summary you intend to use, plus one line on what it
   contains.
3. **Branch** from an up-to-date `main`:
   ```bash
   git switch main && git pull --ff-only
   git switch -c feat/<N>-<short-slug>      # e.g. feat/2-game-engine
   ```
4. **Commit following the plan, one approved step at a time.** For each plan item:
   1. **Propose** how you will implement it, before you write any code for it:
      - the commit message (`type(scope): summary`)
      - the files to create or change
      - the key functions, classes or endpoints, with their signatures
      - design choices and their trade-offs (constants, algorithms, data shapes)
      - the tests that will cover it
      - how to verify it (commands to run, expected output)
   2. **Wait** for the maintainer to approve. They may approve as-is, change details, reorder or
      split the step, or reject it. Revise and propose again until they approve. Never start
      coding a step on your own initiative, even if the previous step was approved.
   3. **Implement** exactly the approved proposal, then commit with the
      [`git-commit`](.claude/skills/git-commit/SKILL.md) skill.
   4. **Report** the short hash, what changed and the check results, then propose the next step.

   If an approved change alters the commit plan (a step added, dropped or merged), update the
   issue comment and say why.
5. **Check locally** before pushing:
   ```bash
   pytest -q
   pre-commit run --all-files
   ```
6. **Push and open the PR** with the [`pr-description`](.claude/skills/pr-description/SKILL.md)
   skill. The body must contain `Closes #<N>`.
7. **Review the PR** with the [`pr-review`](.claude/skills/pr-review/SKILL.md) skill and post the
   review on the PR. Fix blocking findings with new commits.
8. **Write the digest** with the [`digest`](.claude/skills/digest/SKILL.md) skill, committed to the
   same branch as `docs(digest): add digest for #<N>`.
9. **Stop.** The maintainer reviews and merges (merge commit, so planned commits stay on `main`).
   Agents never merge their own PRs.

## Rules

- **Authorship:** commits and PRs carry only the maintainer's authorship from git config. No
  `Co-Authored-By` trailers, no "Generated with ..." footers, no `--author` overrides.
- **Never** use `--no-verify`, force-push, rewrite pushed history, or delete branches without asking.
  Amending is fine only for commits that have not been pushed.
- Stage explicit paths. Never commit `.venv/`, `__pycache__/`, Q-tables (`*.npz`) or secrets.
- **Determinism:** every source of randomness takes an explicit seed (`random.Random(seed)`,
  `np.random.default_rng(seed)`). Never use the global RNG.
- **Layering:** `engine` knows nothing about RL or Flask; `env` wraps `engine` + `bot`; `agent` knows
  only state tuples and actions; `web` only reads snapshots and sends commands.
- **Thread safety:** state shared between the training thread and request handlers is accessed
  under a lock, or handed over as an immutable snapshot.

## Layout

```
pong_rl/        engine, bot, env, agent, training, cli, web/
tests/          pytest suite
docs/digest/    one learning digest per issue
.github/         workflows/ci.yml: pre-commit + full pytest on every PR and push to main
.claude/skills/ git-commit, pr-description, pr-review, digest
```
