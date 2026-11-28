# #1: Scaffold: Flask app factory, package layout, pyproject.toml, CLI (train, serve), README

PR: #12 · Branch: `feat/1-scaffold`

## Must Understand

**The app factory and why there is no global app.** `create_app(config)` in
`pong_rl/web/__init__.py` builds a brand-new `Flask` object on every call. It applies
`DEFAULT_CONFIG`, then whatever `config` you pass, then registers the routes. Nothing is created at
import time, so tests can build several apps side by side without them leaking into each other.
`tests/test_web.py::test_apps_are_independent` checks exactly that. Later issues will hang the
training thread and its lock on the app (or on an object the factory creates), never on a module
global.

```python
app = create_app({"TESTING": True})  # defaults first, then your overrides
```

**Blueprints hold routes, not state.** `pong_rl/web/routes.py` defines `bp = Blueprint("main",
__name__)` at module level, and `create_app` registers it. A blueprint is only a recipe of routes,
so sharing one module-level blueprint between many apps is safe. The rule to keep: put no mutable
data on the blueprint or in `routes.py`. Per-app data goes on the app (`app.config`,
`app.extensions`).

**One source for the version.** `pong_rl/__init__.py` defines `__version__ = "0.1.0"`, and
`pyproject.toml` reads it with `dynamic = ["version"]` plus
`[tool.setuptools.dynamic] version = { attr = "pong_rl.__version__" }`. The CLI's `--version` and
the index page both import that same constant. To bump the version you edit one line, then
reinstall so the installed metadata picks it up.

**`main(argv)` keeps the CLI testable.** `pong_rl/cli.py::main(argv: list[str] | None = None)`
parses `argv` (or `sys.argv` when it's `None`) and calls the subcommand handler that
`set_defaults(func=...)` attached. Tests call `main(["serve", "--port", "8080"])` directly and
replace `Flask.run` with a recorder (`tests/test_cli.py::run_calls`), so no server ever starts in
the suite. The console script `pong-rl = "pong_rl.cli:main"` in `pyproject.toml` uses `main`'s
return value as the exit code.

**Safe server defaults.** `cmd_serve` always calls
`app.run(host=..., port=..., debug=False, threaded=True)`. `127.0.0.1` keeps the server off the
network unless you ask for `--host 0.0.0.0`. `debug=False` is hard-coded with no flag, because the
Werkzeug debugger lets anyone who can reach the page run Python on your machine. `threaded=True`
matters later: an SSE stream holds a request open, so without threads it would block every other
request.

## Good to Know

- **Package data must be declared.** `pip install -e .` reads templates straight from the source
  tree, so a missing template only shows up in a normal install. The line
  `[tool.setuptools.package-data] "pong_rl.web" = ["templates/*.html"]` ships `index.html` in the
  wheel. This PR checked it by building a wheel and listing its contents.
- **`packages.find include = ["pong_rl*"]`** stops setuptools from also packaging `tests/` or other
  top-level folders as importable packages.
- **`pre-commit run --all-files` only sees tracked files.** On brand-new untracked files, ruff and
  check-toml report "(no files to check)". Stage the files first, then run the hooks.
- **ruff check and ruff format are two hooks.** In commit 3, `ruff check` flagged two lines over
  100 characters (E501) and `ruff format` wrapped them in the same run. After a hook rewrites
  files, `git add` them again and repeat the commit, never `--no-verify`.
- **argparse exit codes.** Bad usage (no subcommand, `--port 0`, `--port abc`) raises
  `SystemExit(2)`. `--version` raises `SystemExit(0)`. The tests assert both, and `_port` turns
  out-of-range ports into a usage error rather than a socket error.
- **argparse over click.** It's in the standard library, and two subcommands don't justify another
  dependency.

## Questions to explore

- Delete the `[tool.setuptools.package-data]` table, build a wheel with
  `pip wheel --no-deps . -w dist`, install it into a clean venv and load `/`. What error does Flask
  raise, and why does the editable install hide it?
- Add a second route that stores a counter in a module-level variable and increments it on each
  request. Write a test with two `create_app()` instances. What does it show about global state in
  a factory-based app?
- Run `pong-rl serve` and open two browser tabs on a route that sleeps for 5 seconds. Then change
  `threaded=True` to `False` and repeat. What changes, and what would that mean for an SSE stream?
