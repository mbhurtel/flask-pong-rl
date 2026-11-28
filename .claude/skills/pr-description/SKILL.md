---
name: pr-description
description: Write and open a pull request for an issue in flask-pong-rl using the repo's PR template (Summary, Linked issue, Changes per commit, How to test, Screenshots/Notes). Use after the planned commits for an issue are pushed.
---

# Open a PR in flask-pong-rl

## Template

Write the body to a scratch file (not inside the repo), then pass it with `--body-file`.

~~~markdown
## Summary
<2–3 sentences: what this PR adds and why, in plain words.>

## Linked issue
Closes #<N>

## Changes
- `<short-hash>` <commit summary>: <one line on what it contains>
- `<short-hash>` <commit summary>: <...>

## How to test
```bash
pip install -e ".[dev]"
pytest -q tests/test_<area>.py
<any CLI or browser step, e.g. pong-rl serve, then open http://127.0.0.1:5000/watch>
```
Expected: <what the reviewer should see>.

## Screenshots / Notes
<Screenshots for UI changes. Design decisions, trade-offs, known limits, follow-ups.>
~~~

## Rules

- **Changes** lists one bullet per commit, in order. Get them with
  `git log --reverse --format='%h %s' main..HEAD`.
- The body must contain `Closes #<N>` so merging closes the issue.
- **How to test** gives exact commands that work on a fresh clone.
- No "Generated with" footer or any AI attribution.
- The PR title is the issue title, or a Conventional Commits summary for the whole PR, e.g.
  `feat(engine): pure-Python game engine`.

## Steps

```bash
git push -u origin <branch>
gh pr create --base main --head <branch> --title "<title>" --body-file <scratch>/pr-body.md
gh pr view --web   # optional, to check it renders
```

Report the PR URL to the user.
