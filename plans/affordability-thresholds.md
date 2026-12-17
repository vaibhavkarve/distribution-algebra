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
| Household income, per geography | `Lognormal`, fitted to the ACS income brackets or to two quantiles | ACS table B19001 (brackets), B19013 (median) |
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

- **Fitting** ([#146](https://github.com/vaibhavkarve/distribution-algebra/issues/146)):
  the library has no `fit`, so until it lands the Lognormal parameters are
  computed outside the library from the quantiles or brackets and passed to
  `Lognormal.from_normal_mean_var`.
- **Mixtures** ([#87](https://github.com/vaibhavkarve/distribution-algebra/issues/87)):
  Greater Boston and the state are populations of towns or tracts, each with its
  own income distribution. Their income is a mixture weighted by household
  counts. Until mixtures land, use one Lognormal per region fitted to the
  region's own ACS brackets.
- **Heavy upper tail**: ACS tops out at the "$200,000 or more" bracket, and
  incomes are not exactly Lognormal. The fit should match the brackets below the
  cap and the result should state how well it does, which belongs with #146.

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

Fitting one Lognormal to the 16 income brackets (B19001, least squares on the
cumulative shares) gives:

| Geography | $\mu$ | $\sigma$ | Fitted median | ACS median | Largest CDF error at a bracket edge |
| --- | --- | --- | --- | --- | --- |
| Boston city | 11.386 | 1.334 | $88,047 | $94,755 | 5.2 points |
| Massachusetts | 11.474 | 1.111 | $96,229 | $101,341 | 4.4 points |
| Five counties pooled | 11.597 | 1.154 | $108,768 | | 4.6 points |

The fit is usable but biased. The share of households with income of $100,000
or more is 48.0% in the Boston brackets and 46.2% under the fitted Lognormal;
at $75,000 it is 57.9% against 54.8%. For Massachusetts the pairs are 50.6%
against 48.6% and 61.6% against 58.9%. A single Lognormal understates the upper
half by two to three points and the fitted median is 5 to 7% too low. The
notebook should show this error next to every answer, and a better family or a
mixture ([#87](https://github.com/vaibhavkarve/distribution-algebra/issues/87))
may be needed.

Not retrieved: the HUD income limits. `huduser.gov` answers automated requests
with a bot challenge, so they come from a manual download of the fiscal-year
spreadsheet. Zillow, Boston open data and MassGIS are not needed for this
problem.

The query shape, with the key supplied by an environment variable and never
written to a file:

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
   geography and shows the fit error against the ACS brackets.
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
2. **Fit.** Compute a Lognormal for income and rent per geography from the
   bracket counts (least squares on the bracket cumulative shares, capped at the
   top bracket). Replace this with `Lognormal.fit` when
   [#146](https://github.com/vaibhavkarve/distribution-algebra/issues/146) lands.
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
5. **Publish.** Link the exported notebook from the docs, or host it as a marimo
   WebAssembly app so readers need no install.
6. **Mixtures.** When [#87](https://github.com/vaibhavkarve/distribution-algebra/issues/87)
   lands, replace the single regional fit with a household-weighted mixture of
   tract or town fits.
