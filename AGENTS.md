# Agent instructions

How to work on `distribution-algebra`. These rules apply to every change,
whoever or whatever makes it.

## Workflow

- One pull request per change.
- Use American English spelling everywhere: code, identifiers, comments,
  docstrings, docs, images, commit messages, pull requests and issues (for
  example "centered", "behavior", "maximize" and "labeled", with "toward"
  rather than "towards"). Keep the spelling that a third-party name or setting
  requires, such as the `blue grey` theme color in `mkdocs.yml`.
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
- A merge to `main` releases a new patch version automatically when it changes
  `distribution_algebra/`, `pyproject.toml`, `README.md` or `LICENSE`.
  Docs-, test- and CI-only merges don't release. Put `[skip release]` in the
  PR title to skip a release anyway.
- In `.github/workflows`, pin every action to a full commit hash with its
  version in a comment, and set `persist-credentials: false` on checkouts in
  jobs that don't push.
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

- Test public behavior and invariants only, never private helpers or internal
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

Don't add a `Bernoulli` distribution: `Binomial(1, p)` covers it. In labels and
docs, write it as `Bin(1, p)`, not `Bern(p)`.

1. Implement `draw`, `pdf`, `mean`, `var`, `median`, `mode` and `support`, plus any
   exact algebra rules. For `cdf`, `_sf`, `_isf` and `_ppf`, set `_scipy` to the
   matching `scipy.stats` distribution and implement `_scipy_params`, which returns
   its keyword arguments; override a method only where scipy's answer is not exact.
   Without scipy, implement all four.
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
  - `scipy.stats.hypergeom.cdf` and `sf` return `nan` between whole numbers, so
    round down first.

## Infographic

- The README infographics (`docs/assets/algebra-combining`,
  `algebra-transforming` and `algebra-inference`, all `.png`) list
  every exact rule. `docs/assets/algebra.png` and `.svg` are frozen copies of
  the old single image, which the PyPI pages of past releases load from `main`:
  don't delete or redraw them. Any change that adds, removes or changes an exact rule, an
  operation or a distribution updates it in the same pull request: edit the rows
  in `scripts/make_brand_assets.py`, run `just brand`, and update the images'
  alt text in `README.md`.
- Check the infographic against the code whenever a PR touches an exact rule.
  The source of truth is the "Exact rules" list in each module's docstring (and
  `functions._exact_extremum` for `minimum` and `maximum`). In the same PR:
  - Go through every bullet of the "Exact rules" list of each module you
    changed, and every module whose rules your change can reach (for example a
    new sum rule for `Binomial` is also a rule of the new distribution). Each
    bullet needs a row, or must be shown by a more general row. Rows come in
    groups: sums, products, special cases, with a constant, functions,
    minimum and maximum, conditioning, mixtures.
  - Label rows with the general rule, not one example: `Bin(m,p) + Bin(n,p) =
    Bin(m+n,p)`, never `Bin(5,p)`. The picture may use specific numbers.
  - Put every condition the rule needs in the label: same `p` or same scale
    appears as the same symbol on both sides, `c > 0` goes in the pill, and a
    different parameter (`p ≠ q`) is stated.
  - Draw the most general rule the code supports. If the code handles `Beta`
    with one shape equal to 1, the row is the Beta rule, and `Uniform` is a
    special case of it.
  - Update the images' alt text in `README.md` so it lists the same rules.
  - View the redrawn PNGs before committing, and check that
    no label is cut off and no bars overflow their frame.
  - Before opening the PR, list in the PR description which rows you added,
    changed or removed (or that no exact rule changed).
- Show a special case of another distribution (such as `Exponential`, a
  `Gamma` with shape 1) once under "Special cases", not as repeated rules.
- Keep the style: Okabe-Ito-derived colors at least 3:1 on white, text at
  least 4.5:1, and TeX-style math labels.
- Don't edit the version in its footer by hand. The release workflow redraws
  it on every release.

## Docs

- The API reference pages (`docs/<module>.md`) are generated by `just _write_md`
  and ignored by git. A new hand-written page needs a `!docs/<name>.md` line in
  `.gitignore`.
- Pages speak only to the reader. Never describe how a page was built,
  plotted or tested.
- Images use plain Markdown, with no `{ width=... }` attributes or raw `<img>`
  tags.

## Issues

Always open an issue for a failing test, including a flaky one that passes when
run again. Do this even if you fix it straight away. Check first that no open
issue already covers it.

Every issue you open gets exactly one effort label, set when you open it:

- `effort: S`: under about an hour.
- `effort: M`: a few hours to a day.
- `effort: L`: several days.
- `effort: XL`: a week or more, or needs design first.

Judge it from the scope of the issue, and match how older issues were
labeled.

## Contributions

Outside contributions come as issues only. See [CONTRIBUTING.md](CONTRIBUTING.md).
