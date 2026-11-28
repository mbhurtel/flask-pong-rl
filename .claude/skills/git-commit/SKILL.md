---
name: git-commit
description: Write a Conventional Commits message and commit in flask-pong-rl, passing the pre-commit hooks (ruff, whitespace, commit-msg check). Use for every commit in this repo, including each item of an issue's commit plan.
---

# Commit in flask-pong-rl

## Message format

```
<type>(<scope>): <imperative summary, lower case, <= 72 chars, no period>

<Why the change is needed, then what changed. Wrap at ~72 chars.
Use "- " bullets for several independent changes.>
```

- **type:** `feat`, `fix`, `test`, `docs`, `chore`, `ci` or `refactor`. Anything else is rejected by
  the `conventional-pre-commit` hook.
- **scope** (optional but preferred): `engine`, `bot`, `env`, `agent`, `train`, `web`, `cli`, `ci`,
  `skills` or `digest`.
- The body is optional for trivial changes and required otherwise.
- **No trailers.** No `Co-Authored-By`, no "Generated with" line, no mention of AI. Author comes
  from git config; never pass `--author`.

Examples:
```
feat(engine): add paddle collisions and scoring
test(env): cover rewards and episode termination
ci: add GitHub Actions workflow with training smoke test
```

## Before you write code: approval gate

Every commit that is part of an issue's plan needs the maintainer's approval **before**
implementation (see AGENTS.md, workflow step 4). Present the proposal in this form, then stop and
wait:

```markdown
### Proposed commit <k>/<total>: `<type>(<scope>): <summary>`
**Files:** <paths to create or change>
**Implementation:** <key functions/classes/endpoints with signatures; main logic in a few bullets>
**Design choices:** <constants, algorithms, trade-offs, alternatives considered>
**Tests:** <test names and what they assert>
**Verify:** <commands and expected result>

Approve, or tell me what to change.
```

Only "approve", "go", "yes" or an equally clear go-ahead counts. If the reply proposes changes,
fold them in, show the revised proposal, and wait again. Do not combine the next step's work into
this commit.

## Steps

1. Look before staging: `git status --short` and `git diff`.
2. Stage explicit paths (`git add pong_rl/engine.py tests/test_engine.py`). Do not stage `.venv/`,
   `__pycache__/`, `*.npz`, secrets or scratch files.
3. Commit through a heredoc so the body keeps its formatting:
   ```bash
   git commit -F - <<'EOF'
   feat(engine): add game state and ball physics

   Body text here.
   EOF
   ```
4. **If a hook fails:**
   - `ruff-format`, `end-of-file-fixer` or `trailing-whitespace` rewrote files: review the change,
     `git add` the same paths again and rerun the same commit command.
   - `ruff-check` reports an error it cannot fix: fix the code, then commit again.
   - `conventional-pre-commit` failed: fix the message.
   - Never use `--no-verify`.
5. Verify: `git log -1 --format='%h %an%n%B'` shows the right author and no trailer.
6. A commit that has **not been pushed** may be amended (`git commit --amend`). A pushed one may not:
   add a new `fix` commit instead.
