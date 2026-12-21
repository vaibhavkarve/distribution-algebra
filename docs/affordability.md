# Who can afford the rent?

> **Draft.** This page is a draft analysis and a work in progress. Its numbers
> and conclusions may change.

How many households can afford a given rent? This page answers that for the
City of Boston, the five-county region around it and Massachusetts, side by side, from the Census
Bureau's American Community Survey (ACS) and HUD's income limits. The Census
reports incomes only as counts of households in income brackets, so each
geography's incomes are first fitted with a smooth curve, and the curve then
answers questions about any rent. It is a small exploration of one dataset, not
a housing study.

The five-county region here means Suffolk, Middlesex, Norfolk, Essex and
Plymouth counties together. It is the sum of those five counties, not an official
Census or HUD area.

## The data

The Census does not publish individual households' incomes. It publishes how
many households fall in each income bracket, for example how many earn between
\$10,000 and \$15,000 a year, and that is all the income data the page starts
from. Rents are published the same way, as counts of renter households by
monthly gross rent (rent plus utilities).

| Data | Source |
| --- | --- |
| Households by income bracket and by gross-rent bracket, median income and rent | ACS 2019-2023 5-year estimates, tables B19001, B25063, B19013 and B25064 |
| Income limits at 30%, 50% and 80% of the area median income | HUD User, fiscal year 2025, Boston-Cambridge-Quincy, MA-NH HUD Metro FMR Area |

| | Boston city | Five-county region | Massachusetts |
| --- | --- | --- | --- |
| Households | 279,216 | 1,747,202 | 2,762,070 |
| Median household income reported by the Census | \$94,755 | none for the five counties together | \$101,341 |

The Census median comes straight from the survey (table B19013). Later we
compare it with the median of the fitted curve. HUD publishes its limits for the
Boston-Cambridge-Quincy area only, so the same limits are used for every
geography. The tables behind this page are in the repository's
`data/affordability/` folder.

## The question

A common rule of thumb says that rent should take at most 30% of a household's
income. Under that rule, a monthly rent $R$ needs a yearly income of at least
$12R / t$, where $t = 0.30$ is the threshold. Three questions follow:

1. What share of households earn at least the income that a given rent needs?
2. What share of households fall at or below the income limits that HUD, the US
   Department of Housing and Urban Development, uses to define low-income
   households? HUD sets those limits as a percentage of the area median income
   (AMI), and they depend on household size.
3. Turned around: what is the highest rent that a given share of households can
   afford?

The Census counts answer these only at bracket edges. To answer for any rent,
we first fit a smooth curve to the counts.

## Fitting a curve to the brackets

We want a function that gives, for any income, the share of households earning
less. Two families of curves are tried. Both describe positive quantities with
a long tail of large values, which suits incomes.

- **Gamma**, with a shape $k$ and a scale $\theta$. Its mean is $k\theta$.
- **Lognormal**: incomes whose logarithm follows a bell curve with mean $\mu$
  and standard deviation $\sigma$.

Their densities, which give the relative likelihood of each income $x$, are

$$\text{Gamma:}\quad f(x) = \frac{x^{k-1} e^{-x/\theta}}{\Gamma(k)\cdot\theta^{k}}$$

$$\text{Lognormal:}\quad f(x) = \frac{1}{x\cdot\sigma\sqrt{2\pi}}\cdot e^{-z^2/2}, \quad z = \frac{\ln x-\mu}{\sigma}$$

**How the parameters are chosen.** Let $F$ be the share of households with
income below $x$ under a candidate curve. A bracket from $a$ to $b$ should then
hold a share $F(b)-F(a)$ of households. If bracket $j$ holds $n_j$ households,
the probability of seeing exactly the observed counts is proportional to

$$\prod_j \bigl(F(b_j)-F(a_j)\bigr)^{n_j}.$$

We pick the parameters that make this as large as possible, which is called
maximum likelihood. The open-ended top bracket (\$200,000 or more) has
$b=\infty$ and $F(\infty)=1$. The library does the fit with `fit_brackets`:

```python
from distribution_algebra import Gamma, Lognormal

# Fit a Gamma and a Lognormal to the Census income brackets.
income_fit = Gamma.fit_brackets(income_edges, income_counts)
lognormal_fit = Lognormal.fit_brackets(income_edges, income_counts)
income = income_fit.distribution
```

**How good is the fit.** The statistic `ks` (the Kolmogorov-Smirnov statistic)
is the largest gap, over all bracket edges, between the share of households
below that edge in the data and under the fitted curve. A value of 0 would be a
perfect match, and 0.016 means the curve is within 1.6 percentage points of the
data at every edge. It checks only the bracket edges, not the shape between
them.

| | Boston city | Five-county region | Massachusetts |
| --- | --- | --- | --- |
| Gamma shape $k$ | 0.97 | 1.22 | 1.25 |
| Gamma scale $\theta$ | \$137,560 | \$121,703 | \$105,413 |
| Gamma `ks` | 0.016 | 0.014 | 0.010 |
| Lognormal $\mu$, $\sigma$ | 11.31, 1.33 | 11.54, 1.19 | 11.42, 1.14 |
| Lognormal `ks` | 0.055 | 0.051 | 0.049 |
| Median of the fitted Gamma | \$90,879 | \$110,321 | \$99,168 |
| Median reported by the Census | \$94,755 | none | \$101,341 |

![Census household income counts with the fitted Gamma and Lognormal curves for each geography](assets/affordability/income-fits.png)

In every geography the Gamma matches the data better than the Lognormal, so the
rest of the page uses the Gamma. The bars are the Census counts, drawn as the
share of households per \$10,000 of income so that brackets of different widths
can be compared with the curves. The hatched area marks the top bracket,
\$200,000 or more. The Census gives only one count for it: 21.8% of households
in Boston city, 25.3% in the five-county region and 21.1% in Massachusetts earn that
much, and they are spread over incomes far beyond the edge of the plot. The
curves continue through that area, and the Gamma decides how they are spread.
The fitted Gamma medians are within about 4% of the Census medians.

## Question 1: who earns enough for this rent?

A rent of $R$ dollars a month at threshold $t$ needs a yearly income of
$12R/t$. The share of households that earn at least that much is the area under
the fitted curve to the right of $12R/t$. The library computes it exactly from
the fitted Gamma:

```python
from distribution_algebra import P

# The income this rent needs, and the share of households that earn at least that.
needed_income = monthly_rent * 12 / max_rent_share
can_afford = P(income > needed_income)
```

![Share of households that can afford each monthly rent at a 30% threshold, for each geography](assets/affordability/share-by-rent.png)

The top panel shows the share directly. The three curves are close, so the
bottom panel shows each geography's gap to Massachusetts in percentage points.
At \$2,100 a month, 3.7 points more households in the five-county region can afford the
rent than in Massachusetts, and 3.8 points fewer in Boston city. Boston city
moves above Massachusetts only at rents beyond about \$4,250.

| Monthly rent | Income needed | Boston city | Five-county region | Massachusetts |
| --- | --- | --- | --- | --- |
| \$1,500 | \$60,000 | 63.0% | 70.8% | 68.0% |
| \$2,100 | \$84,000 | 52.6% | 60.1% | 56.4% |
| \$3,000 | \$120,000 | 40.3% | 46.7% | 42.2% |
| \$4,000 | \$160,000 | 29.9% | 34.9% | 30.2% |

## Question 2: how many households fall below HUD's income limits?

HUD publishes income limits for the Boston metro area. Each limit is a
percentage of the area median income, 30%, 50% or 80%, for a household of a
given size, from one person to eight. The question is how many households have
an income at or below each limit. For a limit $L$ that is $F(L)$, the fitted
curve's cumulative share, which the library computes with `cdf`:

```python
# The share of households at or below each HUD income limit.
share_below_limit = income.cdf(hud_limits)
```

![Cumulative share of households by income for each geography, with HUD's income limits as shaded bands](assets/affordability/hud-limits.png)

Each curve is a geography's cumulative share of households by income. The shaded
bands show where HUD's limits fall: each band covers the limits for household
sizes one to eight, with the limit for one person at its left edge and for eight
persons at its right edge. The dots mark the four-person limits. Where a curve
crosses a band, the height of the curve is the share of households at or below
that limit. Because the limits rise with household size, a larger household
falls further right within its band.

HUD's area median income is \$160,900, so its four-person limits are \$49,600
(30%), \$82,700 (50%) and \$132,300 (80%). The share of households at or below
them:

| Four-person limit | Boston city | Five-county region | Massachusetts |
| --- | --- | --- | --- |
| 30% of AMI, \$49,600 | 31.9% | 24.2% | 26.6% |
| 50% of AMI, \$82,700 | 46.9% | 39.3% | 43.0% |
| 80% of AMI, \$132,300 | 63.3% | 57.3% | 61.9% |

The Census income table is not split by household size, so every limit is
compared with all households, whatever their size.

## Question 3: what rent can a chosen share of households afford?

This turns Question 1 around. If a share $s$ of households should be able to
afford a rent, those households must earn at least the income that is exceeded
by exactly $s$ of households. That is the $(1-s)$ quantile of the fitted curve,
which the library computes with `quantile`. The affordable rent is the
threshold times that income, divided by 12 to get a monthly figure:

```python
# The highest rent that a share of households can afford.
affordable_rent = income.quantile(1 - share) * max_rent_share / 12
```

![Highest monthly rent that each share of households can afford at a 30% threshold, for each geography](assets/affordability/rent-by-share.png)

Each row of the chart is a share of households, and its dots are the three geographies' affordable rents. The rent axis is logarithmic, so that the low rents of the 90% row stay legible. The more households we want to cover, the lower the rent.

| Share of households | Boston city | Five-county region | Massachusetts |
| --- | --- | --- | --- |
| 10% | \$7,717 | \$8,132 | \$7,195 |
| 25% | \$4,608 | \$5,122 | \$4,560 |
| 50% | \$2,272 | \$2,758 | \$2,479 |
| 75% | \$923 | \$1,281 | \$1,168 |
| 90% | \$328 | \$544 | \$506 |

The 50% row is the rent that the median income supports at a 30% threshold.

## Extra: rents are uncertain too

The questions above fix one rent. The Census also counts how many renter
households pay each gross rent, so rents can be fitted too. A single curve does
not describe them well, though. Rents come in two clusters: a group of low rents
(subsidized and other low-cost units), and the main market. A **mixture** of two
distributions fits such data, with each component taking its own share of
the units, and each cluster may be of a different kind. The library fits it from
the bracket counts with `Mixture.fit_brackets`, given one family per cluster:

```python
from distribution_algebra import Gamma, Lognormal, Mixture

# Fit a Gamma cluster and a Lognormal cluster to the Census gross-rent brackets
# (these are the families that fit the five-county region best).
rent_fit = Mixture.fit_brackets(rent_edges, rent_counts, [Gamma, Lognormal])
market_rent = rent_fit.distribution
```

![Census gross rent counts with one fitted Gamma and a two-cluster mixture for each geography](assets/affordability/rent-fits.png)

The solid line is the mixture and the shaded areas are its two components. The
dashed line is the best single Gamma. The hatched area is the top bracket,
\$3,500 or more, which holds 12.9% of renter households in Boston city, 8.9% in
the five-county region and 6.4% in Massachusetts. The mixture follows the bars where the
single curve misses the cluster of low rents:

| | Boston city | Five-county region | Massachusetts |
| --- | --- | --- | --- |
| Renter households | 176,629 | 671,141 | 996,834 |
| One Gamma, `ks` | 0.088 | 0.095 | 0.052 |
| One Lognormal, `ks` | 0.129 | 0.136 | 0.089 |
| Families of the two clusters | Lognormal, Lognormal | Gamma, Lognormal | Normal, Gamma |
| Mixture, `ks` | 0.009 | 0.007 | 0.007 |
| Lower cluster: share of units, median rent | 25.2%, \$528 | 16.8%, \$461 | 10.1%, \$344 |
| Upper cluster: share of units, median rent | 74.8%, \$2,428 | 83.2%, \$2,165 | 89.9%, \$1,795 |
| Median rent of the mixture | \$2,076 | \$1,963 | \$1,670 |

In all three geographies the lower cluster sits at a few hundred dollars and
holds a minority of the units, from 10% in Massachusetts to 25% in Boston city.
The rest is a market group centered between \$1,800 and \$2,400.

### Which units can a household afford?

With the fitted rents we can turn Question 1 around: for a household with a
given income, which share of rental units cost no more than 30% of that income?
That is the rent distribution's cumulative share at $t \cdot \text{income} / 12$,
which the library computes with `cdf`:

```python
# The share of rental units that a household with this income can afford.
affordable_units = market_rent.cdf(income * max_rent_share / 12)
```

![Share of rental units a household can afford at each income, with HUD's four-person limits marked](assets/affordability/units-affordable.png)

At HUD's four-person income limits, a household can afford this share of rental
units:

| Four-person limit | Boston city | Five-county region | Massachusetts |
| --- | --- | --- | --- |
| 30% of AMI, \$49,600 (rent up to \$1,240) | 25.3% | 22.7% | 32.0% |
| 50% of AMI, \$82,700 (rent up to \$2,068) | 49.7% | 54.4% | 65.3% |
| 80% of AMI, \$132,300 (rent up to \$3,308) | 84.3% | 88.8% | 92.1% |

Compare this with Question 2: in Boston city 31.9% of households are at or below
the 30% limit, but only 25.3% of rental units cost no more than 30% of it. The
same comparison for the 50% limit is 46.9% of households and 49.7% of units, and
for the 80% limit 63.3% and 84.3%.

### Pairing households with units

Finally, pair a random household with a random rental unit and ask how often the
household's income covers the unit's rent at the 30% threshold:

```python
from distribution_algebra import config_context

# Draw a household income and a rent at random and compare them. The answer is
# sampled, so a seed makes it repeat.
with config_context(rng=0, sample_size=400_000):
    match_share = P(income / market_rent > 12 / max_rent_share)
```

| Pairing | Boston city | Five-county region | Massachusetts |
| --- | --- | --- | --- |
| Any household with any unit, rents from the mixture | 55.9% | 63.4% | 64.4% |
| Any household with any unit, rents from one Gamma | 56.2% | 63.9% | 64.8% |
| Any household with a unit in the lower cluster | 81.8% | 90.7% | 93.3% |
| Any household with a unit in the upper cluster | 47.3% | 57.9% | 61.2% |

These answers are sampled, not exact, so the last digit can move with the seed.
The overall pairing share barely changes whether one Gamma or the mixture
describes rents, within a percentage point, but the split shows where the
difficulty is: a random household can afford a random upper-cluster unit in 47%
of pairings in Boston city and 58% in the five-county region, against 82% and 91% for a
lower-cluster unit.

## Findings

In this dataset, at a 30% threshold:

- A rent of \$2,100 a month needs a yearly income of \$84,000. About 53% of
  households in Boston city, 60% in the five-county region and 56% in Massachusetts earn
  that much.
- Under HUD's limits for a four-person household, 32%, 47% and 63% of Boston
  city's households are at or below the 30%, 50% and 80% limits. The shares are
  lower in the five-county region (24%, 39%, 57%) and Massachusetts (27%, 43%, 62%).
- Half of households can afford a monthly rent of about \$2,272 in Boston city,
  \$2,758 in the five-county region and \$2,479 in Massachusetts, the rents that the
  median income supports.
- The Gamma fit of incomes is within 1.6 percentage points of the Census counts
  at every bracket edge in all three geographies.
- Rents are better described by two clusters than one curve in all three
  geographies. A household at HUD's four-person 30% limit can afford 25% of
  rental units in Boston city, 23% in the five-county region and 32% in Massachusetts.

These figures come from fitted curves, not from direct counts, so treat them as
rough estimates, and read the assumptions below before relying on them.

## Assumptions and simplifications

Everything above rests on the choices below, and each one makes the answer
simpler than reality.

**About the data**

- **One dataset, one period.** The incomes and rents are the Census Bureau's ACS
  five-year estimates for 2019 to 2023, and the income limits are HUD's for
  fiscal year 2025. Dollars from different years are compared without adjusting
  for inflation.
- **Survey estimates without error bars.** ACS counts have sampling error, and
  this page treats them as exact.
- **Brackets, not households.** We know only how many households fall in each
  bracket, so everything inside a bracket is inferred.

**About the fit**

- **The shape is assumed.** We assume that incomes follow a Gamma curve. The
  parameters are chosen to match the brackets, but the true shape inside a
  bracket, and above the \$200,000 top bracket, is a guess. Estimates near the
  edges of the data are the least certain.
- **`ks` checks only the bracket edges.** It does not say how well the curve
  fits between them.
- **Two clusters for rents.** The mixture fits the rent brackets closely, but
  nothing says that its two components are subsidized and market-rate units. Its
  low cluster is a statistical description, not a classification of units.

**About the questions**

- **Incomes are for all households, and rents are for renters.** The income
  table counts every household, owners included. Renters' incomes are typically
  lower, so these shares probably overstate how many renters can afford a given
  rent.
- **Income and rent are drawn independently** in the pairing extra. In practice,
  households sort into units by what they can pay.
- **A fixed share of income.** The threshold is applied to income before taxes,
  and savings, debts, benefits and other costs are ignored. The Census's gross
  rent includes utilities, while the rent in Questions 1 and 3 is a plain rent.
- **One set of HUD limits for every household.** The Census table is not split
  by household size, so each limit is compared with all households. HUD's limits
  are for the whole Boston metro area, not for each geography.
- **Households, not people.** A rent shared by roommates, or a household with
  several earners, counts as one income.
