# Who can afford the rent?

An interactive notebook that answers affordability questions for the City of
Boston, Greater Boston and Massachusetts, using the Census Bureau's household
income and rent tables and HUD's income limits.

**[Open the notebook](notebooks/affordability/index.html)**

Choose a geography, a rent and a rent-to-income threshold. The notebook fits the
geography's household incomes from the Census income brackets and then shows:

- the share of households that can afford the rent, $P(\text{income} > 12 \times
  \text{rent} / \text{threshold})$;
- the share at or below each HUD income limit (30%, 50% and 80% of the area
  median income, for household sizes one to eight);
- the rent that each share of households can afford;
- the share of random household and rental-unit pairings that are affordable,
  with income and rent both uncertain.

The notebook explains the fitting and states its assumptions. It shows only the
`distribution-algebra` code that computes each answer.

## Where the numbers come from

| Data | Source |
| --- | --- |
| Household income and gross rent by bracket, median income and rent | American Community Survey 2019-2023 5-year estimates, tables B19001, B19013, B25063 and B25064 |
| Income limits at 30%, 50% and 80% of the area median income | HUD User, fiscal year 2025, Boston-Cambridge-Quincy, MA-NH HUD Metro FMR Area |

Greater Boston here means Suffolk, Middlesex, Norfolk, Essex and Plymouth
counties together. HUD publishes its limits for the Boston-Cambridge-Quincy area
only, so the same limits are used for every geography in the notebook.

Incomes are fitted with a Gamma distribution, which matches the Census brackets
more closely than a Lognormal. Where a result is sampled rather than exact, the
notebook says so.
