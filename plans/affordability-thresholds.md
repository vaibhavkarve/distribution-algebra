# Plan: affordability thresholds on Boston and Massachusetts data

Problem 5 of [#144](https://github.com/vaibhavkarve/distribution-algebra/issues/144).

The end product is an interactive [marimo](https://marimo.io) notebook,
`notebooks/affordability.py`. A reader picks a geography, a rent, a
rent-to-income threshold and an AMI band with widgets, and sees the affordable
share, the income distribution with the cutoff marked, and the rent that serves
a chosen share of households. The rest of this plan is how to get there.

## Problem

Which share of households can afford a unit at a given rent or price? Planners
usually answer with a point estimate: the median income, one rent, one AMI
(area median income) cutoff. A share needs the whole income distribution, and a
rent that is itself uncertain widens the answer.

Questions to answer, for the City of Boston, Greater Boston and Massachusetts:

- What share of households can afford a rent $r$ at a 30% rent-to-income
  threshold, that is $P(\text{income} > 40\,r)$ with $r$ monthly rent?
- What share is eligible at each HUD income band (30%, 50%, 80% of AMI), and how
  does that share move when the AMI moves?
- What rent keeps 50% or 80% of households under the 30% threshold?

## Proposed solution

| Input | Distribution | Source field |
| --- | --- | --- |
| Household income, per geography | `Gamma` (default) or `Lognormal`, fitted to the ACS income brackets | ACS table B19001 (brackets), B19013 (median) |
| Gross rent, per geography | `Lognormal` | ACS B25063 (brackets), B25064 (median) |
| Rent-to-income threshold | fixed number (0.30) | policy |
| AMI cutoffs | fixed numbers | HUD income limits |

The library then computes, with no sampling:

- `P(income > 40 * rent)` for a fixed rent: an exact Lognormal tail.
- `P(income / rent > 40)` for an uncertain rent: income over rent is a ratio of
  independent Lognormals, which is Lognormal, so the tail is exact.
- `income.quantile(q)`, `income.cdf(0.8 * ami)` for band shares.
- The rent that makes a given share affordable, from `quantile` of income.

What works on `main` today (checked against the current code): fixed-rent and
uncertain-rent affordability, and band shares, all for one Lognormal per
geography.

What needs other issues:

- **Fitting** (added in [#149](https://github.com/vaibhavkarve/distribution-algebra/pull/149),
  closing [#146](https://github.com/vaibhavkarve/distribution-algebra/issues/146)):
  `Lognormal.fit_brackets(edges, counts)` fits the ACS income brackets by maximum
  likelihood, with the open "$200,000 or more" bracket as an infinite last edge,
  and returns a `Fit` whose `ks` is the largest gap at a bracket edge.
- **Mixtures** ([#87](https://github.com/vaibhavkarve/distribution-algebra/issues/87)):
  Greater Boston and the state are populations of towns or tracts, each with its
  own income distribution. Their income is a mixture weighted by household
  counts. Until mixtures land, use one Lognormal per region fitted to the
  region's own ACS brackets.
- **Heavy upper tail**: ACS tops out at the "$200,000 or more" bracket, and
  incomes are not exactly Lognormal. The fit should match the brackets below the
  cap and the result should state how well it does, through `Fit.ks`.

## Data sources

Retrieved on 2026-12-16 from the Census Bureau API, ACS 2019-2023 5-year
estimates (`https://api.census.gov/data/2023/acs/acs5`):

| Geography | Households | Median household income (B19013) | Median gross rent (B25064) | Households at $200,000 or more |
| --- | --- | --- | --- | --- |
| Boston city | 279,216 | $94,755 | $2,093 | 21.8% |
| Suffolk County | 322,184 | $92,859 | $2,069 | 20.5% |
| Middlesex County | 630,939 | $126,779 | $2,126 | 29.6% |
| Norfolk County | 281,408 | $126,497 | $2,072 | 29.8% |
| Essex County | 311,676 | $99,431 | $1,673 | 20.0% |
| Plymouth County | 200,995 | $109,698 | $1,655 | 21.6% |
| Massachusetts | 2,762,070 | $101,341 | $1,687 | 21.1% |

The five counties pooled (Suffolk, Middlesex, Norfolk, Essex, Plymouth) hold
1,747,202 households and stand in for Greater Boston until a metro-area
definition is chosen.

`Lognormal.fit_brackets` on the 16 income brackets (B19001, open top bracket)
gives:

| Geography | $\mu$ | $\sigma$ | Fitted median | ACS median | `ks` (largest CDF gap at a bracket edge) |
| --- | --- | --- | --- | --- | --- |
| Boston city | 11.307 | 1.330 | $81,375 | $94,755 | 0.055 |
| Massachusetts | 11.417 | 1.137 | $90,821 | $101,341 | 0.049 |
| Five counties pooled | 11.536 | 1.186 | $102,285 | | 0.051 |

The fit is usable but biased. The share of households with income of $100,000
or more is 48.0% in the Boston brackets and 43.8% under the fitted Lognormal;
at $75,000 it is 57.9% against 52.4%. For Massachusetts the pairs are 50.6%
against 46.6% and 61.6% against 56.7%. A single Lognormal understates the upper
half by four to six points and the fitted median is 8 to 14% too low (matching
the 22% of households in the top bracket pulls the body down).

`Gamma.fit_brackets` on the same Boston brackets does much better: `ks` 0.016,
median $90,879 against the ACS $94,755, and 46.7% at $100,000 or more against
48.0%. Matching two quantiles instead of all brackets fixes the median but not
the tails: a Lognormal through the 50th and 75th percentiles reproduces the
median ($94,997) and the upper tail, and misses the lower tail (19.0% under
$40,000 against 26.7% observed).

How the notebook handles it:

- Income is a `Gamma` by default, fitted with `Gamma.fit_brackets`. The notebook
  also fits `Lognormal` and shows both `ks` values, so the reader sees how close
  the choice is. Gamma has the smaller `ks` on Boston.
- Fixed-rent questions, `P(income > 40 * rent)`, band shares and the rent that
  serves a chosen share are exact for any family, because they only need
  `cdf` and `quantile`.
- An uncertain rent with a Gamma income divides a Gamma by a Lognormal, which
  has no closed form and falls back to sampling. The notebook says which
  answers are exact and which are sampled. This case is what the numerical
  engine ([#140](https://github.com/vaibhavkarve/distribution-algebra/issues/140))
  would make exact.
- A mixture ([#87](https://github.com/vaibhavkarve/distribution-algebra/issues/87))
  of tract fits is the later fix if no single family reaches a `ks` the notebook
  can call good.

HUD income limits, fiscal year 2025, from the HUD User API
(`https://www.huduser.gov/hudapi/public/il/data/METRO14460MM1120?year=2025`,
retrieved 2026-12-17) for the Boston-Cambridge-Quincy, MA-NH HUD Metro FMR Area:

| Household size | 30% of AMI | 50% of AMI | 80% of AMI |
| --- | --- | --- | --- |
| 1 person | $34,750 | $57,900 | $92,650 |
| 2 people | $39,700 | $66,200 | $105,850 |
| 3 people | $44,650 | $74,450 | $119,100 |
| 4 people | $49,600 | $82,700 | $132,300 |

The area median income (AMI) is $160,900, against an ACS median household income
of $94,755 for Boston city. The HUD figure is for a four-person family across
the whole metro area, so it sits well above the all-households median, and the
notebook says which one each band is measured against. The HUD metro area is a
second definition of "Greater Boston", next to the five pooled counties. The
notebook uses the HUD area for AMI bands and the five counties for ACS incomes,
and says so. Zillow, Boston open data and MassGIS are not needed for this
problem.

The HUD API needs a free token, sent as `Authorization: Bearer ...`; areas are
listed at `fmr/listMetroAreas` and limits come from `il/data/{entityId}`.

The ACS query shape, with the key supplied by an environment variable
(`CENSUS_API_KEY`; the HUD token is `HUD_API_TOKEN`) and never written to a
file:

```text
https://api.census.gov/data/2023/acs/acs5?get=NAME,B19013_001E,B25064_001E&for=place:07000&in=state:25&key=$CENSUS_API_KEY
```

Boston is state 25, place 07000. The API needs a free key. Variables used:
`B19001_002E` to `B19001_017E` (income brackets), `B25063_002E` to
`B25063_027E` (gross rent brackets), `B19013_001E` and `B25064_001E` (medians).

## The notebook

Cells, in order. marimo reruns every dependent cell when a widget changes, so
each answer below updates as the reader moves a control.

1. **Data.** Loads the committed snapshot (see step 1 below) and shows its
   vintage, retrieval date and source table.
2. **Controls.** A dropdown for the geography (Boston, Greater Boston,
   Massachusetts), a slider for monthly rent, a slider for the rent-to-income
   threshold (default 0.30), and a dropdown for the HUD band (30%, 50%, 80% of
   AMI).
3. **Distributions.** Builds the income and rent Lognormals for the chosen
   geography with `fit_brackets` and shows `ks` against the ACS brackets.
4. **Answers.** The share of households that can afford the chosen rent, the
   share under the chosen AMI band, and the rent that keeps a chosen share of
   households under the threshold. With an uncertain rent, the share comes from
   the income/rent ratio.
5. **Plots.** The income density with the cutoff shaded, drawn with Altair
   through `distribution_algebra.altair_plotting` (the `altair` extra). No
   matplotlib.

Code visibility. Only the code that shows how `distribution-algebra` is used
appears on the page: building the income and rent distributions, the
probability queries (`P(...)`, `cdf`, `quantile`) and the income/rent ratio.
Every other cell is hidden with `@app.cell(hide_code=True)`: loading the
snapshot, the widgets, the fit helper, the Altair chart construction and the
layout. Each visible cell is one short, commented step that a reader can copy
into their own session, and its inputs come from the widget values so the
shown code stays in sync with the controls.

## Implementation steps

1. **Pull data.** A script under `scripts/` requests B19001 and B25063 bracket
   counts, plus B19013 and B25064 medians, for Boston city, the Greater Boston
   counties and Massachusetts, and HUD's income limits. It writes a small
   snapshot (CSV) under `notebooks/data/` with the vintage and retrieval date,
   so the notebook runs offline and needs no API key. The snapshot is a few
   kilobytes: the seven geographies above come to under 5 KB, and even every
   Massachusetts census tract (about 1,600 rows of 45 columns) would be roughly
   300 KB as CSV. It is committed to the repository; no external hosting is
   needed.
2. **Fit.** Call `Lognormal.fit_brackets` on the income brackets and the rent
   brackets of each geography, and carry the returned `Fit` (distribution and
   `ks`) into the notebook. The scripts in this step and the notebook need no
   fitting code of their own.
3. **Notebook.** Build `notebooks/affordability.py` with the cells above, in
   the file format of the
   [marimo-notebook skill](https://github.com/marimo-team/skills/tree/main/skills/marimo-notebook)
   (a PEP 723 dependency header, one function per `@app.cell`, UI elements always
   shown). Check it with the skill repository's `wasm-compatibility` check
   (`marimo check --select MW`). `marimo` goes in the `dev` dependency group. `just notebook` runs
   `marimo edit` on it, and `marimo export html` produces a static copy.
4. **Checks.** The notebook is ordinary Python, so `just lint` and
   `just typecheck` cover it. Its calculation cells call plain functions that
   live in the package or in `scripts/`, and tests cover those functions at fixed
   inputs, so coverage stays at 100% and the notebook cannot drift from the
   library.
5. **Publish.** Export the notebook with `marimo export html-wasm` and ship it
   with the docs on GitHub Pages, linked from the docs site, so readers open it
   in a browser with nothing to install; the widgets run in the browser through
   Pyodide. This needs `distribution-algebra` and its dependencies to install in
   Pyodide, which the `wasm-compatibility` check from step 3 confirms.
   `just notebook` runs it locally with `marimo edit`.
6. **Mixtures.** When [#87](https://github.com/vaibhavkarve/distribution-algebra/issues/87)
   lands, replace the single regional fit with a household-weighted mixture of
   tract or town fits.
