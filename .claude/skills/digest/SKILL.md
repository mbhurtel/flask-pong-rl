---
name: digest
description: Write the learning digest for a finished flask-pong-rl issue/PR at docs/digest/<issue#>-<slug>.md, with "Must Understand" and "Good to Know" sections tied to the actual code. Use after the PR is opened and reviewed.
---

# Write a digest

The digest is the learning record for one issue. Someone who reads only the digests should come
away understanding how the project works and why it was built this way.

## File

`docs/digest/<N>-<slug>.md`, using the same slug as the branch (`feat/2-game-engine` →
`docs/digest/2-game-engine.md`). Use `0-agent-setup.md` for the setup PR.

## Template

```markdown
# #<N>: <issue title>

PR: #<PR> · Branch: `feat/<N>-<slug>`

## Must Understand
<3–6 core concepts this issue introduced. For each: a **bold name**, 2–5 sentences explaining it
in plain words, and a link to where it lives in the code (`pong_rl/env.py` plus the function name).
Include a tiny formula or snippet where it helps.>

## Good to Know
<3–6 side details: practical gotchas, alternatives that were rejected and why, tooling quirks.
Shorter than Must Understand.>

## Questions to explore
<2–3 experiments the reader could try, e.g. "Set the shaping reward to 0. How many more episodes
does it take to reach a 50% win rate?">
```

## What goes where

- **Must Understand:** the ideas you need in order to change the code safely. Examples: reward
  design and shaping, exploration vs. exploitation and epsilon decay, rounding continuous state
  into a grid, the Bellman update, SSE vs. polling vs. WebSockets, thread safety and snapshots,
  fixed-timestep physics.
- **Good to Know:** useful but secondary. Examples: drawing with ANSI in a terminal vs. a canvas,
  why seeds are passed in rather than set globally, the limits of the Flask dev server
  (`threaded=True`, not for production), `allow_pickle=False`, CRLF vs. LF on Windows.

## Rules

- Tie every point to this PR's code. No generic textbook filler.
- Use real numbers from this PR where they exist (bin counts, test results, win rates).
- Commit it on the PR branch: `docs(digest): add digest for #<N>`.
