---
name: pr-review
description: Review a flask-pong-rl pull request against the repo checklist (correctness, tests, naming, thread safety, reproducibility, security) and post the review on GitHub with gh. Use after opening a PR, before writing its digest.
---

# Review a PR in flask-pong-rl

## Gather

```bash
gh pr view <PR> --json title,body,files,commits
gh pr diff <PR>
pytest -q && pre-commit run --all-files
```

Read every changed file in full, not only the diff hunks.

## Checklist

**Correctness**
- Does it do what the linked issue's acceptance criteria say? Tick each one off.
- Edge cases: ball exactly on a paddle edge, ball at a wall, zero velocity, empty Q-table,
  `epsilon` at its floor, episode hitting the max-steps cap.
- Off-by-one errors in discretisation bins (a value equal to the upper bound must land in the last
  bin).

**Tests**
- New behaviour has tests. Tests assert behaviour, not implementation details.
- Tests are deterministic (seeded) and fast (the suite stays under ~30 s).

**Naming and structure**
- Names say what things are (`ball_vx`, not `v`). No dead code or commented-out blocks.
- Layering from AGENTS.md is respected (engine has no RL or Flask imports, etc.).

**Thread safety** (any `web/` change)
- Shared state between the training thread and requests is read and written under a lock, or
  handed over as a copy or snapshot.
- Stop uses a `threading.Event`. A second "start" can't spawn a second trainer.
- The SSE generator doesn't hold a lock while it sleeps or yields.

**Reproducibility**
- Every RNG is created from an explicit seed. No `random.random()` or `np.random.*` globals.
- The same seed gives the same training log.

**Security**
- Request input (`POST /input`, `/train` params) is validated: allowed values and bounded numbers.
  Bad input returns 400.
- No `debug=True` by default. The server binds to `127.0.0.1` by default.
- Q-tables load with `np.load(..., allow_pickle=False)`. No `pickle`, `eval` or shell calls on user
  input.
- No secrets committed.

**Performance**
- No per-frame allocations that grow without bound. Metrics history is capped.

## Write and post

Write the review to a scratch file:

```markdown
## Review

**Verdict:** ✅ ready to merge / ⚠️ changes needed

### Blocking
- `path/file.py:42`: <problem> → <suggested fix>

### Nits
- `path/file.py:10`: <suggestion>

### Checklist
- [x] Correctness  - [x] Tests  - [x] Naming  - [x] Thread safety (n/a)
- [x] Reproducibility  - [x] Security
```

Post it:
```bash
gh pr review <PR> --comment --body-file <scratch>/review.md
```

GitHub does not let you approve your own PR, so post it as a `--comment` review. Use
`gh pr comment` for follow-up replies.

If there are blocking findings, fix them with new commits on the branch (`fix(<scope>): ...`), push,
and add a short comment listing what changed.
