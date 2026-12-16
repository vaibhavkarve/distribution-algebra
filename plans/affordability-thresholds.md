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

Reachability checked on 2026-12-16 from a network that allows only a
fixed list of hosts. Every official host below was refused, so no
table could be pulled directly.

| Source | Reached? | Notes |
| --- | --- | --- |
| Census Bureau API (`api.census.gov`), ACS 5-year tables | Metadata only | Variable definitions load (B19001, B19013, B25063, B25064 confirmed for the 2023 5-year release). Data queries redirect to a "Missing Key" page: they need a free API key. |
| Census FTP (`www2.census.gov`) | No | Refused. |
| HUD User (`huduser.gov`), income limits and Fair Market Rents | No | Host allowed, but it answers automated requests with a bot challenge instead of the file. |
| Boston open data (`data.boston.gov`) | No | Refused. |
| MassGIS / mass.gov parcels | No | Refused. |
| Zillow research data | No | Refused. |
| Google BigQuery public dataset `census_bureau_acs` | Host reachable, no credentials | Would give ACS tables by place and county, but needs a Google Cloud project. |
| Wikipedia (`en.wikipedia.org`) | Yes | Quotes Census figures with citations. |

Figures retrieved from Wikipedia on 2026-12-16, each quoting a Census product:

| Quantity | Value | Quoted source |
| --- | --- | --- |
| Boston, median household income, 2024 | $97,791 | Census `data.census.gov` profile (Wikipedia, "Boston") |
| Boston, median family income, 2024 | $110,710 | same |
| Massachusetts, median household income, 2023 | $101,341 | Census QuickFacts (Wikipedia, "List of Massachusetts locations by per capita income") |
| Massachusetts, per capita income, 2023 | $56,284 | same |

These show the inputs are of the expected size, and each gives the median of a
Lognormal income ($\mu = \ln \text{median}$). A median alone does not fix the
spread, so $\sigma$ needs a second quantile or the bracket counts, and none of
the shares in this plan can be reported until they are pulled. The Greater
Boston figure was not found in a reachable source.

The ACS data queries need a free Census API key, passed as `&key=...`, for
example:

```text
https://api.census.gov/data/2023/acs/acs5?get=NAME,B19013_001E,B25064_001E&for=place:07000&in=state:25&key=KEY
```

Boston is state 25, place 07000. The state is `for=state:25`. Greater Boston is
the counties of the Boston-Cambridge-Newton metro area. The variable names
`B19001_001E` to `B19001_017E` (income brackets), `B25063_001E` to
`B25063_027E` (rent brackets), `B19013_001E` and `B25064_001E` (medians) are
confirmed against the Census variable listing; the data values are not yet
retrieved. HUD income limits are published as a spreadsheet per fiscal year and
need a manual download.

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
5. **Plots.** The income density with the cutoff shaded, using the library's
   plotting extra.

## Implementation steps

1. **Pull data.** A script under `scripts/` requests B19001 and B25063 bracket
   counts, plus B19013 and B25064 medians, for Boston city, the Greater Boston
   counties and Massachusetts, and HUD's income limits. It writes a small
   snapshot (CSV) under `notebooks/data/` with the vintage and retrieval date,
   so the notebook runs offline and needs no API key.
2. **Fit.** Compute a Lognormal for income and rent per geography from the
   bracket counts (least squares on the bracket cumulative shares, capped at the
   top bracket). Replace this with `Lognormal.fit` when
   [#146](https://github.com/vaibhavkarve/distribution-algebra/issues/146) lands.
3. **Notebook.** Build `notebooks/affordability.py` with the cells above.
   `marimo` goes in the `dev` dependency group. `just notebook` runs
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
