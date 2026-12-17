# /// script
# dependencies = [
#     "marimo",
#     "altair>=5.5.0",
#     "pandas>=2.0",
#     "distribution-algebra>=0.1.73",
# ]
# requires-python = ">=3.11"
# ///

"""Interactive notebook: who can afford the rent in Boston, Greater Boston and Massachusetts."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    from math import inf

    import altair as alt
    import marimo as mo
    import pandas as pd

    from distribution_algebra import Gamma, Lognormal, P, config_context
    from distribution_algebra.altair_plotting import plot

    return Gamma, Lognormal, P, alt, config_context, inf, mo, pd, plot


@app.cell(hide_code=True)
def _(mo):
    # Phones: wrap long lines of shown code instead of scrolling sideways, and let
    # wide outputs shrink to the screen.
    mo.Html(
        """
        <style>
        .cm-content { white-space: pre-wrap !important; word-break: break-word; }
        .cm-line { word-break: break-word; }
        .marimo-cell, .output-area, .output { max-width: 100%; }
        .vega-embed { max-width: 100%; }
        </style>
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Who can afford the rent?

    Pick a place, a rent and a rent-to-income threshold. The notebook fits the
    place's household incomes from the Census Bureau's income brackets, then
    answers three questions with `distribution-algebra`: what share of households
    can afford the rent, what share falls under a HUD income band, and what rent
    a chosen share of households can afford.

    The code you see is the `distribution-algebra` code. Data loading, widgets
    and chart drawing are hidden.
    """)
    return


@app.cell(hide_code=True)
def _(mo, pd):
    import io
    import urllib.request
    from pathlib import Path

    DATA = mo.notebook_location() / "public"

    def read_table(name: str) -> pd.DataFrame:
        """Read one CSV file from `public/`, on disk or over HTTP in the browser.

        The bytes are read here and handed to pandas, because given a URL pandas
        treats a `Content-Encoding: gzip` response header as a gzipped body even
        though the browser has already decoded it.
        """
        location = str(DATA / name)
        if "://" in location:
            with urllib.request.urlopen(location) as response:
                content = response.read()
        else:
            content = Path(location).read_bytes()
        return pd.read_csv(io.BytesIO(content))

    brackets = read_table("brackets.csv")
    medians = read_table("medians.csv")
    hud = read_table("hud_limits.csv")
    sources = read_table("sources.csv")

    FIVE_COUNTIES = [
        "Suffolk County",
        "Middlesex County",
        "Norfolk County",
        "Essex County",
        "Plymouth County",
    ]
    GREATER_BOSTON = "Greater Boston (five counties)"
    GEOGRAPHIES = ["Boston city", GREATER_BOSTON, "Massachusetts"]
    return (
        FIVE_COUNTIES,
        GEOGRAPHIES,
        GREATER_BOSTON,
        brackets,
        hud,
        medians,
        sources,
    )


@app.cell(hide_code=True)
def _(FIVE_COUNTIES, GREATER_BOSTON, brackets, inf):
    def bracket_data(geography: str, kind: str) -> tuple[list[float], list[float]]:
        """Return the bracket edges and household counts for a geography.

        Greater Boston is the five counties added together.
        """
        names = FIVE_COUNTIES if geography == GREATER_BOSTON else [geography]
        rows = brackets[brackets.geography.isin(names) & (brackets.kind == kind)]
        rows = rows.groupby(["lower", "upper"], dropna=False, as_index=False).households.sum()
        rows = rows.sort_values("lower")
        edges = [0.0, *rows.upper.fillna(inf).tolist()]
        return edges, rows.households.tolist()

    return (bracket_data,)


@app.cell(hide_code=True)
def _(GEOGRAPHIES, mo):
    geography = mo.ui.dropdown(GEOGRAPHIES, value="Boston city", label="Place")
    rent = mo.ui.slider(500, 6000, step=50, value=2100, label="Monthly rent ($)", show_value=True)
    threshold = mo.ui.slider(
        0.2, 0.5, step=0.01, value=0.30, label="Rent-to-income threshold", show_value=True
    )
    persons = mo.ui.dropdown(
        {str(n): n for n in range(1, 9)}, value="4", label="Household size (HUD limits)"
    )
    band = mo.ui.dropdown(
        {"30% of AMI": 30, "50% of AMI": 50, "80% of AMI": 80},
        value="80% of AMI",
        label="HUD income band",
    )
    share = mo.ui.slider(
        0.1, 0.95, step=0.01, value=0.5, label="Share of households", show_value=True
    )
    mo.hstack([geography, rent, threshold, persons, band, share], justify="start", wrap=True, gap=1)
    return band, geography, persons, rent, share, threshold


@app.cell
def _(Gamma, Lognormal, bracket_data, geography):
    # Household incomes: fit a Gamma and a Lognormal to the Census income brackets.
    income_edges, income_counts = bracket_data(geography.value, "income")
    income_fit = Gamma.fit_brackets(income_edges, income_counts)
    lognormal_fit = Lognormal.fit_brackets(income_edges, income_counts)

    income = income_fit.distribution  # Gamma is the default: it fits these brackets better.
    return income, income_fit, lognormal_fit


@app.cell(hide_code=True)
def _(geography, income_fit, lognormal_fit, medians, mo):
    _row = medians[medians.geography == geography.value]
    _acs = f"\\${_row.income_median.iloc[0]:,.0f}" if len(_row) else "not published"
    mo.md(f"""
    **Fit quality** (`ks` is the largest gap between the fitted and observed share
    of households at a bracket edge; 0 is a perfect match).
    Gamma: `ks` = {income_fit.ks:.3f}, median \\${income_fit.distribution.median:,.0f}.
    Lognormal: `ks` = {lognormal_fit.ks:.3f}, median \\${lognormal_fit.distribution.median:,.0f}.
    Census median household income: {_acs}.
    """)
    return


@app.cell
def _(P, income, rent, threshold):
    # What income does this rent need? Rent is at most `threshold` of income.
    needed_income = rent.value * 12 / threshold.value

    # Share of households that earn at least that: an exact Gamma tail probability.
    can_afford = P(income > needed_income)
    return can_afford, needed_income


@app.cell(hide_code=True)
def _(can_afford, mo, needed_income, rent, threshold):
    mo.md(f"""
    A rent of **\\${rent.value:,}** a month at a {threshold.value:.0%} threshold needs
    an income of **\\${needed_income:,.0f}** a year.
    **{can_afford:.1%}** of households earn that much.
    """)
    return


@app.cell
def _(band, hud, income, persons):
    # HUD's income limit for this band and household size, in the Boston metro area.
    _limit = hud[(hud.ami_share == band.value) & (hud.persons == persons.value)]
    band_limit = float(_limit.limit.iloc[0])

    # Share of households with income at or below the limit: the cdf of the fit.
    under_band = income.cdf(band_limit)
    return band_limit, under_band


@app.cell(hide_code=True)
def _(band, band_limit, hud, mo, persons, under_band):
    _ami = hud.median_income.iloc[0]
    mo.md(f"""
    HUD's limit at {band.value}% of the area median income (\\${_ami:,}) for a
    {persons.value}-person household is **\\${band_limit:,.0f}**. **{under_band:.1%}**
    of households are at or below it. The same limit is applied to every
    household here, whatever its size.
    """)
    return


@app.cell
def _(income, share, threshold):
    # The rent that `share` of households can afford: they earn at least the
    # (1 - share) quantile of income, and rent is `threshold` of income per month.
    income_needed = income.quantile(1 - share.value)
    affordable_rent = income_needed * threshold.value / 12
    return affordable_rent, income_needed


@app.cell(hide_code=True)
def _(affordable_rent, mo, share, threshold):
    mo.md(f"""
    **{share.value:.0%}** of households can afford a rent up to
    **\\${affordable_rent:,.0f}** a month at a {threshold.value:.0%} threshold.
    """)
    return


@app.cell
def _(Gamma, Lognormal, bracket_data, geography):
    # Rents are uncertain too: fit the Census gross-rent brackets the same way,
    # and keep whichever of Gamma and Lognormal matches them better.
    rent_edges, rent_counts = bracket_data(geography.value, "rent")
    rent_fits = [
        Gamma.fit_brackets(rent_edges, rent_counts),
        Lognormal.fit_brackets(rent_edges, rent_counts),
    ]
    rent_fit = min(rent_fits, key=lambda fit: fit.ks)
    market_rent = rent_fit.distribution
    return market_rent, rent_fit


@app.cell
def _(P, config_context, income, market_rent, threshold):
    # A household and a rental unit, both drawn at random: income divided by rent
    # must reach 12 / threshold. A Gamma over a Lognormal has no closed form, so
    # this answer is sampled (fixed seed, so it does not change between runs).
    with config_context(rng=0, sample_size=200_000):
        ratio = income / market_rent
        match_share = P(ratio > 12 / threshold.value)
    return (match_share,)


@app.cell(hide_code=True)
def _(match_share, mo, rent_fit):
    mo.md(f"""
    If both the household and the unit are drawn at random, **{match_share:.1%}**
    of pairings are affordable. This answer is sampled, not exact. Rents were
    fitted with a {type(rent_fit.distribution).__name__} (`ks` = {rent_fit.ks:.3f});
    Boston's rents have a cluster of low, subsidized rents that one smooth
    distribution does not capture.
    """)
    return


@app.cell
def _(income_fit, plot):
    # The fitted income density over the Census brackets.
    income_chart = plot(income_fit, width="container")
    return (income_chart,)


@app.cell(hide_code=True)
def _(alt, income_chart, needed_income, pd):
    _rule = (
        alt.Chart(pd.DataFrame({"needed": [needed_income]}))
        .mark_rule(color="#b2182b", strokeWidth=2)
        .encode(x="needed:Q")
    )
    (income_chart + _rule).properties(title="Income the rent needs")
    return


@app.cell(hide_code=True)
def _(mo, sources):
    mo.md(
        "**Data.** "
        + "; ".join(f"{r.vintage} ({r.retrieved})" for r in sources.itertuples())
        + ". Census Bureau and HUD User; the files are in `notebooks/public/`."
    )
    return


if __name__ == "__main__":
    app.run()
