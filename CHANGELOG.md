# Changelog

Each published version of `distribution-algebra` and what it added, newest first.
Every merged pull request is released as a new patch version.

## 0.1.140 (2027-01-01)

- Compute sums of many or long-tailed terms numerically, such as Lognormals ([#274](https://github.com/vaibhavkarve/distribution-algebra/pull/274)).

## 0.1.139 (2027-01-01)

- Compute the pdf, cdf and quantile of random sums without sampling ([#273](https://github.com/vaibhavkarve/distribution-algebra/pull/273)).

## 0.1.138 (2026-12-31)

- Add InverseGamma, the reciprocal of a Gamma ([#267](https://github.com/vaibhavkarve/distribution-algebra/pull/267)).

## 0.1.137 (2026-12-31)

- Return Beta for a Gamma's share of a sum of same-scale Gammas ([#271](https://github.com/vaibhavkarve/distribution-algebra/pull/271)).

## 0.1.136 (2026-12-31)

- Return an event when comparing a sampled random sum with a number ([#270](https://github.com/vaibhavkarve/distribution-algebra/pull/270)).

## 0.1.135 (2026-12-30)

- Release only when the package changes, and push bumps with a deploy key ([#75](https://github.com/vaibhavkarve/distribution-algebra/pull/75)).
- Skip a release only when the commit title asks for it ([#268](https://github.com/vaibhavkarve/distribution-algebra/pull/268)).
- Remove unused assets, the demo plot gallery, Normal.from_sample and duplicate README sections ([#269](https://github.com/vaibhavkarve/distribution-algebra/pull/269)).

## 0.1.134 (2026-12-30)


## 0.1.133 (2026-12-30)

- Compute sums with no closed form numerically, with an error bound ([#265](https://github.com/vaibhavkarve/distribution-algebra/pull/265)).

## 0.1.132 (2026-12-28)

- Make mixture fitting faster and more robust ([#263](https://github.com/vaibhavkarve/distribution-algebra/pull/263)).

## 0.1.131 (2026-12-28)

- Fit mixtures of count distributions ([#262](https://github.com/vaibhavkarve/distribution-algebra/pull/262)).

## 0.1.130 (2026-12-28)

- Show the exp and log rules once in the infographic ([#257](https://github.com/vaibhavkarve/distribution-algebra/pull/257)).

## 0.1.129 (2026-12-28)

- Add the Pareto distribution ([#249](https://github.com/vaibhavkarve/distribution-algebra/pull/249)).

## 0.1.128 (2026-12-28)

- Add the Weibull distribution ([#248](https://github.com/vaibhavkarve/distribution-algebra/pull/248)).

## 0.1.127 (2026-12-28)

- Fix truncated moments that fail to converge on a very wide interval ([#256](https://github.com/vaibhavkarve/distribution-algebra/pull/256)).

## 0.1.126 (2026-12-28)

- Add figures to the fitting data page ([#253](https://github.com/vaibhavkarve/distribution-algebra/pull/253)).

## 0.1.125 (2026-12-27)

- List code contributors in the README ([#252](https://github.com/vaibhavkarve/distribution-algebra/pull/252)).

## 0.1.124 (2026-12-27)

- Give a Mixture with an infinite mean an infinite variance ([#251](https://github.com/vaibhavkarve/distribution-algebra/pull/251)).

## 0.1.123 (2026-12-27)

- Add normal_approx and ks_distance ([#245](https://github.com/vaibhavkarve/distribution-algebra/pull/245)).

## 0.1.122 (2026-12-27)

- Use American English spelling throughout ([#244](https://github.com/vaibhavkarve/distribution-algebra/pull/244)).

## 0.1.121 (2026-12-27)

- Fix a flaky cdf test next to a steep Beta4 or Uniform end ([#243](https://github.com/vaibhavkarve/distribution-algebra/pull/243)).

## 0.1.120 (2026-12-26)

- Fix truncated StudentT moments that did not converge ([#242](https://github.com/vaibhavkarve/distribution-algebra/pull/242)).

## 0.1.119 (2026-12-26)

- Add the Hypergeometric distribution ([#240](https://github.com/vaibhavkarve/distribution-algebra/pull/240)).

## 0.1.118 (2026-12-26)

- Fix IrwinHall quantiles that failed to converge far in the tail ([#241](https://github.com/vaibhavkarve/distribution-algebra/pull/241)).

## 0.1.117 (2026-12-26)

- Add the Laplace distribution ([#238](https://github.com/vaibhavkarve/distribution-algebra/pull/238)).

## 0.1.116 (2026-12-26)

- Add agent rules on failing-test issues and Bernoulli ([#235](https://github.com/vaibhavkarve/distribution-algebra/pull/235)).

## 0.1.115 (2026-12-26)

- Add random_sum for sums of a random number of independent terms ([#230](https://github.com/vaibhavkarve/distribution-algebra/pull/230)).

## 0.1.114 (2026-12-26)

- Allow one ulp of rounding in the truncated Normal cdf test ([#233](https://github.com/vaibhavkarve/distribution-algebra/pull/233)).

## 0.1.113 (2026-12-26)

- Pin GitHub Actions to commit hashes and limit credentials in CI ([#231](https://github.com/vaibhavkarve/distribution-algebra/pull/231)).

## 0.1.112 (2026-12-26)

- Seed the volatility-drag test ([#229](https://github.com/vaibhavkarve/distribution-algebra/pull/229)).

## 0.1.111 (2026-12-25)

- Fix Cauchy.fit tolerance for data far from unit scale ([#222](https://github.com/vaibhavkarve/distribution-algebra/pull/222)).
- Test Beta4 fixed ends and bracket family selection ([#225](https://github.com/vaibhavkarve/distribution-algebra/pull/225)).

## 0.1.110 (2026-12-25)

- Test that a fit's histogram is on the density scale ([#227](https://github.com/vaibhavkarve/distribution-algebra/pull/227)).

## 0.1.109 (2026-12-25)

- Test truncated Normal cdf in the far tail, drop redundant discrete table in cdf ([#223](https://github.com/vaibhavkarve/distribution-algebra/pull/223)).
- Test conditioning near-degenerate and wide-support cases ([#224](https://github.com/vaibhavkarve/distribution-algebra/pull/224)).

## 0.1.108 (2026-12-25)

- Add Student's t distribution ([#216](https://github.com/vaibhavkarve/distribution-algebra/pull/216)).

## 0.1.107 (2026-12-25)

- Credit author in README intro sentence ([#215](https://github.com/vaibhavkarve/distribution-algebra/pull/215)).

## 0.1.106 (2026-12-23)

- Add the logo and banner to every infographic image ([#214](https://github.com/vaibhavkarve/distribution-algebra/pull/214)).

## 0.1.105 (2026-12-23)

- Credit SciPy and point users to scipy.stats for advanced needs ([#206](https://github.com/vaibhavkarve/distribution-algebra/pull/206)).

## 0.1.104 (2026-12-23)

- Add IrwinHall and exact sums of equally wide Uniforms ([#205](https://github.com/vaibhavkarve/distribution-algebra/pull/205)).

## 0.1.103 (2026-12-23)

- Explain AIC in the Mathematical theory page ([#204](https://github.com/vaibhavkarve/distribution-algebra/pull/204)).

## 0.1.102 (2026-12-22)

- Keep mixtures exact under products, powers, functions, extrema and truncation ([#203](https://github.com/vaibhavkarve/distribution-algebra/pull/203)).

## 0.1.101 (2026-12-22)

- Estimate the number of tries in Binomial.fit ([#202](https://github.com/vaibhavkarve/distribution-algebra/pull/202)).

## 0.1.100 (2026-12-22)

- Estimate the end points in Beta4.fit (#152) ([#201](https://github.com/vaibhavkarve/distribution-algebra/pull/201)).

## 0.1.99 (2026-12-22)

- Compute Beta.median from the exact inverse CDF ([#199](https://github.com/vaibhavkarve/distribution-algebra/pull/199)).

## 0.1.98 (2026-12-22)

- Leave rounding-level mean/variance ties out of the Negative Binomial moments test ([#198](https://github.com/vaibhavkarve/distribution-algebra/pull/198)).
- Clamp scipy reference variance at 0 in moments test ([#200](https://github.com/vaibhavkarve/distribution-algebra/pull/200)).

## 0.1.97 (2026-12-21)

- Stop Binomial support at the counts that can happen when p is 0 or 1 ([#196](https://github.com/vaibhavkarve/distribution-algebra/pull/196)).

## 0.1.96 (2026-12-21)

- Stop PoissonBinomial support at the last count that can happen ([#194](https://github.com/vaibhavkarve/distribution-algebra/pull/194)).

## 0.1.95 (2026-12-21)


## 0.1.94 (2026-12-21)

- Require an effort label on every issue ([#190](https://github.com/vaibhavkarve/distribution-algebra/pull/190)).
- Fix Beta tail quantile accuracy ([#189](https://github.com/vaibhavkarve/distribution-algebra/pull/189)).

## 0.1.93 (2026-12-21)

- Choose the best-fitting family with best_fit and best_fit_brackets ([#186](https://github.com/vaibhavkarve/distribution-algebra/pull/186)).

## 0.1.92 (2026-12-21)

- Remove the "Who can afford the rent?" docs page ([#184](https://github.com/vaibhavkarve/distribution-algebra/pull/184)).

## 0.1.91 (2026-12-21)

- Simplify repeated code: shared scipy methods, operator helpers, plotting layers ([#185](https://github.com/vaibhavkarve/distribution-algebra/pull/185)).

## 0.1.90 (2026-12-21)

- Seed the sampled puzzle blocks that never seeded ([#182](https://github.com/vaibhavkarve/distribution-algebra/pull/182)).

## 0.1.89 (2026-12-21)

- Build the sdist with pax tar headers ([#183](https://github.com/vaibhavkarve/distribution-algebra/pull/183)).

## 0.1.88 (2026-12-21)

- Make the minimum and maximum of Poisson-binomials exact ([#180](https://github.com/vaibhavkarve/distribution-algebra/pull/180)).

## 0.1.87 (2026-12-21)

- Add PoissonBinomial, the number of successes with different trial probabilities ([#178](https://github.com/vaibhavkarve/distribution-algebra/pull/178)).

## 0.1.86 (2026-12-18)

- Remove download badges from README ([#173](https://github.com/vaibhavkarve/distribution-algebra/pull/173)).

## 0.1.85 (2026-12-18)

- Name the five-county region correctly on the affordability page and mark the page as a draft ([#172](https://github.com/vaibhavkarve/distribution-algebra/pull/172)).

## 0.1.84 (2026-12-18)

- Fit mixtures with a different family for each component ([#170](https://github.com/vaibhavkarve/distribution-algebra/pull/170)).

## 0.1.83 (2026-12-18)

- Add fit_brackets to Beta, ChiSquared, Cauchy and Uniform ([#169](https://github.com/vaibhavkarve/distribution-algebra/pull/169)).

## 0.1.82 (2026-12-18)

- Replace the affordability notebook with a docs page covering Boston, Greater Boston and Massachusetts ([#168](https://github.com/vaibhavkarve/distribution-algebra/pull/168)).

## 0.1.81 (2026-12-18)

- Add Mixture.fit and fit_brackets for bimodal data, and exact shifting, scaling and sums of mixtures ([#160](https://github.com/vaibhavkarve/distribution-algebra/pull/160)).

## 0.1.80 (2026-12-18)

- Show fitting to data in the infographic ([#161](https://github.com/vaibhavkarve/distribution-algebra/pull/161)).

## 0.1.79 (2026-12-17)

- Add Mixture, a random variable that is one of several distributions chosen with given odds ([#159](https://github.com/vaibhavkarve/distribution-algebra/pull/159)).

## 0.1.78 (2026-12-17)

- Rewrite the affordability notebook prose and chart every HUD limit and share at once ([#158](https://github.com/vaibhavkarve/distribution-algebra/pull/158)).

## 0.1.77 (2026-12-17)

- Turn the affordability notebook into a narrative with live charts ([#157](https://github.com/vaibhavkarve/distribution-algebra/pull/157)).

## 0.1.76 (2026-12-17)

- Fix the affordability notebook's data read on GitHub Pages ([#156](https://github.com/vaibhavkarve/distribution-algebra/pull/156)).

## 0.1.75 (2026-12-17)

- Fix the affordability notebook's browser data read and check it in CI ([#155](https://github.com/vaibhavkarve/distribution-algebra/pull/155)).

## 0.1.74 (2026-12-17)

- Add an affordability notebook for Boston and Massachusetts (#144) ([#147](https://github.com/vaibhavkarve/distribution-algebra/pull/147)).

## 0.1.73 (2026-12-17)

- Add fitting distributions to data (#146) ([#149](https://github.com/vaibhavkarve/distribution-algebra/pull/149)).

## 0.1.72 (2026-12-17)

- Reword the AI banner and add a changelog ([#143](https://github.com/vaibhavkarve/distribution-algebra/pull/143)).

## 0.1.71 (2026-12-17)

- Fix Beta quantiles by checking them against the cdf and bisecting when scipy's inverse is wrong ([#138](https://github.com/vaibhavkarve/distribution-algebra/pull/138)).

## 0.1.70 (2026-12-17)

- Add the Mathematical theory docs page ([#137](https://github.com/vaibhavkarve/distribution-algebra/pull/137)).

## 0.1.69 (2026-12-15)

- Add conditioning and correlation ([#136](https://github.com/vaibhavkarve/distribution-algebra/pull/136)).

## 0.1.68 (2026-12-14)

- Add `Categorical` and `Die`, with dice puzzles ([#134](https://github.com/vaibhavkarve/distribution-algebra/pull/134)).

## 0.1.67 (2026-12-13)

- Raise a clear `ZeroDivisionError` when dividing by zero ([#133](https://github.com/vaibhavkarve/distribution-algebra/pull/133)).

## 0.1.66 (2026-12-13)

- Add `abs()` of random variables, exact for a centred Normal and a symmetric Uniform ([#131](https://github.com/vaibhavkarve/distribution-algebra/pull/131)).

## 0.1.65 (2026-12-13)

- Add the `Cauchy` distribution ([#132](https://github.com/vaibhavkarve/distribution-algebra/pull/132)).

## 0.1.64 (2026-12-13)

- Add the `NegativeBinomial` and `Geometric` distributions ([#130](https://github.com/vaibhavkarve/distribution-algebra/pull/130)).

## 0.1.63 (2026-12-13)

- Add `minimum` and `maximum` of random variables ([#129](https://github.com/vaibhavkarve/distribution-algebra/pull/129)).

## 0.1.62 (2026-12-13)

- Add the `config_context` context manager ([#128](https://github.com/vaibhavkarve/distribution-algebra/pull/128)).

## 0.1.61 (2026-12-13)

- Add `exp`, `log`, `sin` and `cos` of random variables ([#127](https://github.com/vaibhavkarve/distribution-algebra/pull/127)).

## 0.1.60 (2026-12-13)

- Seed the sampled edge-case tests ([#126](https://github.com/vaibhavkarve/distribution-algebra/pull/126)).

## 0.1.59 (2026-12-13)

- Extend the infographic with truncation, probabilities, Gamma special cases and a version footer ([#121](https://github.com/vaibhavkarve/distribution-algebra/pull/121)).

## 0.1.58 (2026-12-13)

- Add probability queries like `P(X > c)` and `P(X > Y)` ([#120](https://github.com/vaibhavkarve/distribution-algebra/pull/120)).
- Add AGENTS.md with the project's working rules ([#125](https://github.com/vaibhavkarve/distribution-algebra/pull/125)).

## 0.1.57 (2026-12-13)

- Fix Beta and Binomial quantiles and truncated-moment accuracy ([#124](https://github.com/vaibhavkarve/distribution-algebra/pull/124)).

## 0.1.56 (2026-12-13)

- Make `Exponential` a constructor that returns a `Gamma` ([#123](https://github.com/vaibhavkarve/distribution-algebra/pull/123)).

## 0.1.55 (2026-12-13)

- Test exact distributions with Hypothesis properties, fixing two bugs they found ([#122](https://github.com/vaibhavkarve/distribution-algebra/pull/122)).

## 0.1.54 (2026-12-13)

- Keep a reused variable exact in chains like `X + X + X` ([#119](https://github.com/vaibhavkarve/distribution-algebra/pull/119)).

## 0.1.53 (2026-12-13)

- Add memorylessness, Bessel's correction and rounding error to the puzzles page ([#117](https://github.com/vaibhavkarve/distribution-algebra/pull/117)).

## 0.1.52 (2026-12-13)

- Add `cdf` to sampled distributions ([#116](https://github.com/vaibhavkarve/distribution-algebra/pull/116)).

## 0.1.51 (2026-12-13)

- Keep named distributions exact under identities like `X + 0` and `X * 1` ([#115](https://github.com/vaibhavkarve/distribution-algebra/pull/115)).

## 0.1.50 (2026-12-13)

- Accept outside contributions as issues only ([#112](https://github.com/vaibhavkarve/distribution-algebra/pull/112)).

## 0.1.49 (2026-12-13)

- Share draws when a variable is reused, so `2 * X - X` and similar expressions are correct ([#114](https://github.com/vaibhavkarve/distribution-algebra/pull/114)).

## 0.1.48 (2026-12-12)

- Require docstrings and 100% test coverage; support Python 3.14 ([#113](https://github.com/vaibhavkarve/distribution-algebra/pull/113)).

## 0.1.47 (2026-12-12)

- Add `truncate`, and a public `cdf` on every distribution ([#111](https://github.com/vaibhavkarve/distribution-algebra/pull/111)).

## 0.1.46 (2026-12-12)

- Add `ChiSquared`, with exact sums, scaling and `Normal(0, 1)**2` ([#110](https://github.com/vaibhavkarve/distribution-algebra/pull/110)).

## 0.1.45 (2026-12-12)

- Add the `Uniform` distribution ([#109](https://github.com/vaibhavkarve/distribution-algebra/pull/109)).

## 0.1.44 (2026-12-12)

- Add the "Which distribution?" docs page ([#107](https://github.com/vaibhavkarve/distribution-algebra/pull/107)).

## 0.1.43 (2026-12-12)

- Export `Beta4` from the package ([#108](https://github.com/vaibhavkarve/distribution-algebra/pull/108)).

## 0.1.42 (2026-12-12)

- Add `Exponential`, with exact scaling and Gamma sums ([#106](https://github.com/vaibhavkarve/distribution-algebra/pull/106)).

## 0.1.41 (2026-12-11)

- Add the `Gamma` distribution with exact scaling and same-scale sums ([#105](https://github.com/vaibhavkarve/distribution-algebra/pull/105)).

## 0.1.40 (2026-12-11)

- Add the remaining puzzles to the Puzzles and paradoxes page ([#102](https://github.com/vaibhavkarve/distribution-algebra/pull/102)).

## 0.1.39 (2026-12-11)

- Fix the AI:W logo on the docs site and in dark mode ([#104](https://github.com/vaibhavkarve/distribution-algebra/pull/104)).

## 0.1.38 (2026-12-11)

- Add the AI:W badge and AI-usage banner to the README ([#103](https://github.com/vaibhavkarve/distribution-algebra/pull/103)).

## 0.1.37 (2026-12-10)

- Add the Puzzles and paradoxes docs page with the classic puzzles ([#101](https://github.com/vaibhavkarve/distribution-algebra/pull/101)).

## 0.1.36 (2026-12-10)

- Make the logo, banner and infographic colors accessible ([#100](https://github.com/vaibhavkarve/distribution-algebra/pull/100)).

## 0.1.35 (2026-12-10)

- Use a static BSD-3-Clause license badge ([#94](https://github.com/vaibhavkarve/distribution-algebra/pull/94)).

## 0.1.34 (2026-12-09)

- Show every exact rule in the README infographic ([#93](https://github.com/vaibhavkarve/distribution-algebra/pull/93)).

## 0.1.33 (2026-12-09)

- Fix empty Plotting and Beta4 docs pages ([#92](https://github.com/vaibhavkarve/distribution-algebra/pull/92)).

## 0.1.32 (2026-12-09)

- Relicense from GPL-3.0-or-later to BSD-3-Clause ([#91](https://github.com/vaibhavkarve/distribution-algebra/pull/91)).

## 0.1.31 (2026-12-09)

- Add the new README, logo, banner and docs styling ([#74](https://github.com/vaibhavkarve/distribution-algebra/pull/74)).

## 0.1.30 (2026-12-09)

- Add exact `quantile` and `ci` to named distributions ([#76](https://github.com/vaibhavkarve/distribution-algebra/pull/76)).

## 0.1.29 (2026-12-09)

- Add an optional Vega-Altair plotting backend (`altair` extra) ([#73](https://github.com/vaibhavkarve/distribution-algebra/pull/73)).

## 0.1.28 (2026-12-09)

- Remove leftover type-checker ignores ([#71](https://github.com/vaibhavkarve/distribution-algebra/pull/71)).

## 0.1.27 (2026-12-09)

- Fix vulnerable dependencies and repair the lockfile ([#55](https://github.com/vaibhavkarve/distribution-algebra/pull/55)).
- Export `Binomial` from the package ([#56](https://github.com/vaibhavkarve/distribution-algebra/pull/56)).
- Add CI ([#57](https://github.com/vaibhavkarve/distribution-algebra/pull/57)).
- Drop Python 3.10 ([#58](https://github.com/vaibhavkarve/distribution-algebra/pull/58)).
- Publish releases to PyPI from GitHub Actions ([#60](https://github.com/vaibhavkarve/distribution-algebra/pull/60)).
- Trim runtime dependencies; matplotlib becomes the optional `plot` extra ([#61](https://github.com/vaibhavkarve/distribution-algebra/pull/61)).
- Check types with ty and lint with ruff ([#62](https://github.com/vaibhavkarve/distribution-algebra/pull/62)).
- Add `seed()`, `rng`/`size` arguments, and `quantile`, `std` and `ci` helpers ([#63](https://github.com/vaibhavkarve/distribution-algebra/pull/63)).
- Fix reflected operators such as `5 - X`, `2 / X` and `2 ** X` ([#64](https://github.com/vaibhavkarve/distribution-algebra/pull/64)).
- Fix wrong medians, modes and supports, and `X * 0` crashes ([#65](https://github.com/vaibhavkarve/distribution-algebra/pull/65)).
- Raise real exceptions instead of asserting ([#66](https://github.com/vaibhavkarve/distribution-algebra/pull/66)).
- Treat `X + X` as one random variable, fixing its variance ([#67](https://github.com/vaibhavkarve/distribution-algebra/pull/67)).
- Test closed-form rules against scipy and sampling ([#68](https://github.com/vaibhavkarve/distribution-algebra/pull/68)).
- Add plotting smoke tests ([#69](https://github.com/vaibhavkarve/distribution-algebra/pull/69)).
- Release to PyPI automatically on every merge ([#70](https://github.com/vaibhavkarve/distribution-algebra/pull/70)).

## 0.1.1 to 0.1.26 (2023-01-02 to 2024-07-06)

- The first releases: `Normal`, `Beta`, `Beta4` and `Binomial` distributions, exact algebra rules between them, sampling for everything else, plotting, and documentation. These versions predate pull requests.
