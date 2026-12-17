# Agent instructions

How to work on `distribution-algebra`. These rules apply to every change,
whoever or whatever makes it.

## Workflow

- One pull request per change.
- After every change, run these three in this order, and fix each before moving on:

  ```shell
  just lint       # ruff only (including docstring rules)
  just typecheck  # ty only
  just test       # pytest on Python 3.11 and 3.14, fails below 100% coverage
  ```

  Keep `lint` and `typecheck` as separate recipes. If `just` is missing, install
  it with `uv tool install rust-just`.
- Test only the oldest and newest supported Python versions (3.11 and 3.14),
  locally and in CI.
- To run a subset of tests, pass `--no-cov`, for example
  `uv run pytest tests/test_normal.py --no-cov`.
- Every merge to `main` releases a new patch version automatically.
- `CHANGELOG.md` is written by the release workflow (git-cliff, `cliff.toml`):
  each merged PR's squash-commit title becomes a line, linked to its PR, in the
  new version's section. Write PR titles as changelog lines and don't edit the
  changelog by hand.

## Code

- Every module, class and function outside `tests/` has a Google-style docstring.
  ruff enforces this for public names only. Private (`_name`) and nested
  functions need one too, and reviews check for it by hand.
- Check types when the code is written, not when it runs: no `isinstance`
  or `TypeError` guards against wrong argument types that ty can catch, and
  no tests for them.
- Remove dead code that only internal paths can reach; don't add tests for it.
- No `# pragma: no cover` to reach coverage.

## Tests

- Test public behaviour and invariants only, never private helpers or internal
  state.
- 100% line and branch coverage is enforced on every run. New code needs a
  test for every branch, and coverage must never depend on random draws.
- Consider a [Hypothesis](https://hypothesis.readthedocs.io/) property first
  for every new test. Use fixed examples only when a property doesn't fit:
  too slow per example, or a fixed table that reads better.
- `tests/conftest.py` has the shared tools:
  - `named_distributions()` draws any named distribution with random
    parameters, paired with scipy's version.
  - `with_every_named_distribution(...)` adds every named distribution as an
    explicit `@example`. Put it on each property over named distributions.
  - `rounding(dist, x)` is the rounding slack for float comparisons.
- To check that coverage doesn't depend on random draws, run with only the
  explicit examples (`phases=[Phase.explicit]`). Coverage must still be 100%.
- Cap a slow property at a share of the profile's examples, such as
  `settings(max_examples=max(10, settings().max_examples * 3 // 10))`, not at a
  fixed number. A fixed number would also cap the thorough profile.
- Search harder with `uv run pytest tests --no-cov --hypothesis-profile=thorough`
  (5,000 examples per property).
- No monkeypatching (`pytest.MonkeyPatch`, `unittest.mock.patch`, or
  assigning to `Config` attributes). To change a setting for a test, use
  `config_context` as a `with` block, a decorator or a fixture
  (`with config_context(rng=SEED): yield`). It restores every setting on exit,
  so no test leaks a setting into another. Seed tests whose answers depend on
  the draws with `config_context(rng=SEED)`.

## Adding a named distribution

1. Implement `draw`, `pdf`, `cdf`, `_sf`, `_isf`, `_ppf`, `mean`, `var`,
   `median`, `mode` and `support`, plus any exact algebra rules.
   For a distribution that is a special case of an existing one, consider a
   constructor function instead of a class, as `Exponential` returns a `Gamma`.
2. Export it from `distribution_algebra/__init__.py`, and add it to the API
   Reference in `mkdocs.yml` and to the "Which distribution?" page.
3. Add it to `named_distributions()` and `EVERY_NAMED` in `tests/conftest.py`.
4. Add its exact rules to the README infographic (see below).
5. Run the thorough profile before opening the pull request.

## Numerics

- Don't trust scipy at the edges of the float range. Known problems:
  - `scipy.stats.beta.ppf` can be wrong for small `q` (scipy#26531), so use
    `scipy.special.betaincinv`.
  - `scipy.stats.binom.ppf` can be off by one far in a tail, so check it
    against the cdf.
  - `scipy.stats.binom.pmf` overflows for `0 < p < 1e-307`.

## Infographic

- The README infographic (`docs/assets/algebra.png` and `.svg`) lists every
  exact rule. Any change that adds, removes or changes an exact rule, an
  operation or a distribution updates it in the same pull request: edit the rows
  in `scripts/make_brand_assets.py`, run `just brand`, and update the image's
  alt text in `README.md`.
- Show a special case of another distribution (such as `Exponential`, a
  `Gamma` with shape 1) once under "Special cases", not as repeated rules.
- Keep the style: Okabe-Ito-derived colors at least 3:1 on white, text at
  least 4.5:1, and TeX-style math labels.
- Don't edit the version in its footer by hand. The release workflow redraws
  it on every release.

## Notebook

- `notebooks/affordability.py` runs in the browser (Pyodide) on the docs site, so
  it can fail there when it passes in Python. The `Notebook` workflow exports it
  and loads it in headless Chromium (`just notebook-check`). It runs only when
  the notebook, its data, the check script or the `justfile` change, so run it
  locally after such a change.
- Refresh its Census and HUD data with `just affordability-data`. The keys come
  from `CENSUS_API_KEY` and `HUD_API_TOKEN`; never write them to a file.

## Docs

- Pages speak only to the reader. Never describe how a page was built,
  plotted or tested.
- Images use plain Markdown, with no `{ width=... }` attributes or raw `<img>`
  tags.

## Contributions

Outside contributions come as issues only. See [CONTRIBUTING.md](CONTRIBUTING.md).
