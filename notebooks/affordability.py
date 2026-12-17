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
    import numpy as np
    import pandas as pd

    from distribution_algebra import Gamma, Lognormal, P, config_context

    return Gamma, Lognormal, P, alt, config_context, inf, mo, np, pd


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

    How many households in Boston and Massachusetts could afford a given rent?
    This notebook answers that from one public dataset, the Census Bureau's
    American Community Survey (ACS), using the `distribution-algebra` library to
    turn the Census's income brackets into a smooth distribution it can ask
    questions of. It is a small exploration of that single dataset, not a
    housing study.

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
def _(FIVE_COUNTIES, GREATER_BOSTON, brackets, inf, pd):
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

    def bracket_table(geography: str, kind: str, label: str) -> pd.DataFrame:
        """Return the brackets as a table: a readable range, households and their share."""
        edges, counts = bracket_data(geography, kind)
        names = [
            f"${lo:,.0f} or more" if hi == inf else f"${lo:,.0f} to ${hi:,.0f}"
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
        total = sum(counts)
        return pd.DataFrame(
            {
                label: names,
                "Households": [f"{c:,.0f}" for c in counts],
                "Share": [f"{c / total:.1%}" for c in counts],
            }
        )

    return bracket_data, bracket_table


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
    return band, geography, persons, rent, share, threshold


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The data

    The Census Bureau does not publish every household's income. It publishes
    **how many households fall in each income bracket**: for example, how many
    earn between \$10,000 and \$15,000 a year. That table is all we start with.
    Choose a place to see it.
    """)
    return


@app.cell(hide_code=True)
def _(bracket_table, geography, hud, medians, mo, sources):
    _geo = geography.value
    _medians = medians[medians.geography == _geo]
    _note = (
        f"Census median household income for this place: \\${_medians.income_median.iloc[0]:,.0f}."
        if len(_medians)
        else "The Census does not publish a single median for the five counties together."
    )
    mo.vstack(
        [
            geography,
            mo.md("**Households by yearly income bracket**"),
            mo.ui.table(
                bracket_table(_geo, "income", "Yearly income"),
                selection=None,
                show_download=False,
                page_size=20,
            ),
            mo.md(_note),
            mo.accordion(
                {
                    "Rents: households by monthly gross rent bracket": mo.ui.table(
                        bracket_table(_geo, "rent", "Monthly gross rent"),
                        selection=None,
                        show_download=False,
                        page_size=30,
                    ),
                    "HUD income limits for the Boston metro area": mo.ui.table(
                        hud[["ami_share", "persons", "limit"]].rename(
                            columns={
                                "ami_share": "Percent of area median income",
                                "persons": "Household size",
                                "limit": "Income limit ($)",
                            }
                        ),
                        selection=None,
                        show_download=False,
                        page_size=24,
                    ),
                    "Where the data comes from": mo.md(
                        "\n".join(
                            f"- {r.vintage}, retrieved {r.retrieved} ([source]({r.url}))"
                            for r in sources.itertuples()
                        )
                    ),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The question

    Take a monthly rent. A common rule of thumb says rent should be at most
    some share of income, often 30%. So a rent needs a minimum yearly income,
    and the question is:

    1. **What share of households earn at least that much?**
    2. **What share of households fall under a HUD income limit?** HUD is the
       US housing department; its limits are the income cutoffs, as a percent of
       the area median income (AMI), that decide who qualifies for housing aid.
    3. **Turned around: what rent can a chosen share of households afford?**

    The brackets only tell us the share of households in each range. To answer
    for any rent, not just rents that fall on a bracket edge, we first fit a
    smooth distribution to the brackets.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The toggles

    Each toggle sits next to the chart it changes, so you can drag it and watch
    the numbers and the shaded area move.

    - **Place** (above, with the data) changes the data and every fit and chart.
    - **Monthly rent** and the **rent-to-income threshold** set the income a rent
      needs. The threshold is the largest share of income that rent may take; 30%
      is a convention, not a law of nature. Both move Question 1, and the
      threshold also moves Question 3 and the rent-pairing extra.
    - **Household size** and **HUD income band** pick one of HUD's income limits,
      which moves Question 2.
    - **Share of households** moves Question 3.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fitting a distribution to the brackets

    `Gamma.fit_brackets` finds the Gamma distribution that makes the observed
    bracket counts most likely (maximum likelihood). The open-ended top bracket
    ("\$200,000 or more") is handled by passing `inf` as its upper edge. We also
    fit a Lognormal to compare. The code below is all it takes:
    """)
    return


@app.cell
def _(Gamma, Lognormal, bracket_data, geography):
    # Household incomes: fit a Gamma and a Lognormal to the Census income brackets.
    income_edges, income_counts = bracket_data(geography.value, "income")
    income_fit = Gamma.fit_brackets(income_edges, income_counts)
    lognormal_fit = Lognormal.fit_brackets(income_edges, income_counts)

    income = income_fit.distribution  # Gamma is the default: it fits these brackets better.
    return income, income_edges, income_counts, income_fit, lognormal_fit


@app.cell(hide_code=True)
def _(alt, np, pd):
    from distribution_algebra.altair_plotting import PDF_COLOR, SAMPLE_COLOR

    MONEY = "$,.0f"
    PERCENT = ".0%"

    def per_10k(dist, grid):
        """Return the density of `dist` on `grid`, as the share of households per $10,000."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nan_to_num(dist.pdf(grid) * 10_000.0, posinf=np.nan)

    def bracket_bars(edges, counts, xmax):
        """Return bars for the finite brackets, as the share of households per $10,000."""
        edges = np.asarray(edges)
        counts = np.asarray(counts)
        finite = np.isfinite(edges[1:]) & (edges[1:] <= xmax)
        density = counts[finite] / counts.sum() / np.diff(edges)[finite] * 10_000.0
        data = pd.DataFrame(
            {"start": edges[:-1][finite], "end": edges[1:][finite], "density": density}
        )
        return (
            alt.Chart(data)
            .mark_bar(color=SAMPLE_COLOR, opacity=0.45, binSpacing=0)
            .encode(
                x2="end:Q",
                y2=alt.datum(0),
                tooltip=[
                    alt.Tooltip("start:Q", title="From", format=MONEY),
                    alt.Tooltip("end:Q", title="To", format=MONEY),
                    alt.Tooltip("density:Q", title="Share per $10,000", format=".2%"),
                ],
            )
        )

    def curve(dist, xmax, name, color, dash=None):
        """Return a line of the fitted density over `0..xmax`."""
        grid = np.linspace(1.0, xmax, 400)
        data = pd.DataFrame({"x": grid, "density": per_10k(dist, grid), "Curve": name})
        return (
            alt.Chart(data)
            .mark_line(color=color, strokeDash=dash or [1, 0], strokeWidth=2)
            .encode(x="x:Q", y="density:Q", tooltip=[alt.Tooltip("x:Q", format=MONEY)])
        )

    def axes(xlabel, xmax, ylabel="Share of households per $10,000"):
        """Return axis encodings for the x field `x`, the x field `start` and the y field."""

        def x_axis(field):
            """Return an x axis over `0..xmax` for the given field."""
            return alt.X(
                f"{field}:Q",
                title=xlabel,
                axis=alt.Axis(format=MONEY, labelOverlap=True, tickCount=5),
                scale=alt.Scale(domain=[0, xmax], nice=False),
            )

        return {
            "x": x_axis("x"),
            "start": x_axis("start"),
            "y": alt.Y("density:Q", title=ylabel, axis=alt.Axis(format=".1%", tickCount=5)),
        }

    return MONEY, PDF_COLOR, PERCENT, SAMPLE_COLOR, axes, bracket_bars, curve, per_10k


@app.cell(hide_code=True)
def _(
    PDF_COLOR,
    alt,
    axes,
    bracket_bars,
    curve,
    geography,
    income,
    income_counts,
    income_edges,
    income_fit,
    lognormal_fit,
    medians,
    mo,
    np,
    pd,
):
    _xmax = 400_000.0
    _top_share = income_counts[-1] / sum(income_counts)
    _top_from = income_edges[-2]
    _frame = pd.DataFrame(
        {
            "x": [_xmax * 0.98],
            "density": [0.0],
            "label": [f"{_top_share:.0%} earn ${_top_from / 1000:,.0f}k or more (not drawn)"],
        }
    )
    _note = (
        alt.Chart(_frame)
        .mark_text(align="right", baseline="middle", fontSize=11)
        .encode(x="x:Q", y=alt.value(30), text="label:N")
    )
    _median = (
        alt.Chart(pd.DataFrame({"x": [float(income.median)]}))
        .mark_rule(strokeDash=[4, 4], color="#555")
        .encode(x="x:Q")
    )
    _median_label = (
        alt.Chart(pd.DataFrame({"x": [float(income.median)], "t": ["fitted median"]}))
        .mark_text(align="left", dx=4, dy=-4, baseline="top", fontSize=11, color="#555")
        .encode(x="x:Q", y=alt.value(4), text="t:N")
    )
    _bars = bracket_bars(income_edges, income_counts, _xmax)
    _gamma = curve(income, _xmax, "Gamma", PDF_COLOR)
    _logn = curve(lognormal_fit.distribution, _xmax, "Lognormal", "#2a9d8f", dash=[5, 3])
    _ax = axes("Household income per year", _xmax)
    _chart = alt.layer(
        _bars.encode(x=_ax["start"], y=_ax["y"]),
        _gamma.encode(x=_ax["x"], y=_ax["y"]),
        _logn.encode(x=_ax["x"], y=_ax["y"]),
        _median,
        _median_label,
        _note,
    ).properties(
        width="container",
        height=300,
        title=[geography.value, "income brackets and two fitted curves"],
    )
    _acs = medians[medians.geography == geography.value]
    _acs_text = (
        f"Census median household income: \\${_acs.income_median.iloc[0]:,.0f}."
        if len(_acs)
        else ""
    )
    mo.vstack(
        [
            mo.md(
                f"""
    **Reading the chart.** Blue bars are the Census counts (the share of households
    per \\$10,000 of income inside each bracket). The red line is the fitted Gamma
    and the dashed green line the fitted Lognormal. The closer a curve follows the
    bars, the better the fit.

    `ks` is the largest gap between a fitted curve and the observed share of
    households at a bracket edge; 0 would be a perfect match.
    Gamma: `ks` = {income_fit.ks:.3f}, median \\${income.median:,.0f}.
    Lognormal: `ks` = {lognormal_fit.ks:.3f}, median
    \\${lognormal_fit.distribution.median:,.0f}. {_acs_text}
    The Gamma matches better here, so the rest of the notebook uses it.
    """
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 1: who earns enough for this rent?

    A rent of \$R a month at threshold $t$ needs a yearly income of $12R / t$. The
    share of households with at least that income is a tail probability of the
    fitted income distribution, and `distribution-algebra` computes it exactly.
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
def _(
    PDF_COLOR,
    alt,
    axes,
    can_afford,
    curve,
    geography,
    income,
    mo,
    needed_income,
    np,
    pd,
    per_10k,
    rent,
    threshold,
):
    _xmax = max(400_000.0, needed_income * 1.5)
    _grid = np.linspace(needed_income, _xmax, 300)
    _area_data = pd.DataFrame({"x": _grid, "density": per_10k(income, _grid)})
    _ax = axes("Household income per year", _xmax)
    _area = (
        alt.Chart(_area_data)
        .mark_area(color=PDF_COLOR, opacity=0.35)
        .encode(x=_ax["x"], y=_ax["y"], y2=alt.datum(0))
    )
    _line = curve(income, _xmax, "Gamma", PDF_COLOR).encode(x=_ax["x"], y=_ax["y"])
    _flip = needed_income > _xmax * 0.55
    _rule = (
        alt.Chart(pd.DataFrame({"x": [needed_income]}))
        .mark_rule(color="#222", strokeWidth=2)
        .encode(x="x:Q")
    )
    _label = (
        alt.Chart(
            pd.DataFrame(
                {
                    "x": [needed_income],
                    "t": [f"needs ${needed_income:,.0f} a year"],
                }
            )
        )
        .mark_text(
            align="right" if _flip else "left",
            dx=-5 if _flip else 5,
            baseline="top",
            fontSize=12,
            fontWeight="bold",
        )
        .encode(x="x:Q", y=alt.value(6), text="t:N")
    )
    _share_label = (
        alt.Chart(
            pd.DataFrame(
                {
                    "x": [needed_income],
                    "t": [f"{can_afford:.1%} earn at least this"],
                }
            )
        )
        .mark_text(
            align="right" if _flip else "left",
            dx=-5 if _flip else 5,
            baseline="top",
            fontSize=11,
        )
        .encode(x="x:Q", y=alt.value(24), text="t:N")
    )
    _chart = alt.layer(_area, _line, _rule, _label, _share_label).properties(
        width="container",
        height=280,
        title=[geography.value, f"households that can afford ${rent.value:,} a month"],
    )
    mo.vstack(
        [
            mo.hstack([rent, threshold], justify="start", wrap=True, gap=1),
            mo.md(
                f"""
    A rent of **\\${rent.value:,}** a month at a {threshold.value:.0%} threshold needs
    an income of **\\${needed_income:,.0f}** a year. In this fit,
    **{can_afford:.1%}** of households earn that much. That is the shaded area
    under the curve, to the right of the line.
    """
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 2: how many households are under a HUD income limit?

    HUD publishes income limits for the Boston metro area, by household size and
    as a percent of the area median income. Here the question is how many
    households in the chosen place earn at or below a limit. That is the
    fitted distribution's cumulative probability.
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
def _(
    PDF_COLOR,
    alt,
    axes,
    band,
    band_limit,
    curve,
    geography,
    hud,
    income,
    mo,
    np,
    pd,
    per_10k,
    persons,
    under_band,
):
    _ami = hud.median_income.iloc[0]
    _xmax = max(400_000.0, band_limit * 1.5)
    _grid = np.linspace(1.0, band_limit, 300)
    _ax = axes("Household income per year", _xmax)
    _area = (
        alt.Chart(pd.DataFrame({"x": _grid, "density": per_10k(income, _grid)}))
        .mark_area(color=PDF_COLOR, opacity=0.35)
        .encode(x=_ax["x"], y=_ax["y"], y2=alt.datum(0))
    )
    _line = curve(income, _xmax, "Gamma", PDF_COLOR).encode(x=_ax["x"], y=_ax["y"])
    _rule = (
        alt.Chart(pd.DataFrame({"x": [band_limit]}))
        .mark_rule(color="#222", strokeWidth=2)
        .encode(x="x:Q")
    )
    _flip = band_limit > _xmax * 0.55
    _text = alt.layer(
        *[
            alt.Chart(pd.DataFrame({"x": [band_limit], "t": [text]}))
            .mark_text(
                align="left" if not _flip else "right",
                dx=5 if not _flip else -5,
                baseline="top",
                fontSize=size,
                fontWeight=weight,
            )
            .encode(x="x:Q", y=alt.value(y), text="t:N")
            for text, y, size, weight in [
                (f"HUD limit ${band_limit:,.0f}", 6, 12, "bold"),
                (f"{under_band:.1%} at or below", 24, 11, "normal"),
            ]
        ]
    )
    _chart = alt.layer(_area, _line, _rule, _text).properties(
        width="container",
        height=280,
        title=[geography.value, f"households at or below the {band.value}% limit"],
    )
    mo.vstack(
        [
            mo.hstack([persons, band], justify="start", wrap=True, gap=1),
            mo.md(
                f"""
    HUD's limit at {band.value}% of the area median income (\\${_ami:,}) for a
    {persons.value}-person household is **\\${band_limit:,.0f}**. **{under_band:.1%}**
    of households are at or below it. The same limit is applied to every
    household here, whatever its size, because the Census table does not split
    income brackets by household size.
    """
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 3: what rent can a chosen share of households afford?

    This turns Question 1 around. If a share $s$ of households should be able to
    afford the rent, they must earn at least the $(1-s)$ quantile of income, and
    the rent is the threshold's share of that income each month.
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
def _(
    PDF_COLOR,
    affordable_rent,
    alt,
    geography,
    income,
    mo,
    np,
    pd,
    rent,
    share,
    threshold,
):
    _grid = np.linspace(0.0, 6000.0, 300)
    _afford = 1 - income.cdf(_grid * 12 / threshold.value)
    _data = pd.DataFrame({"rent": _grid, "share": _afford})
    _x = alt.X(
        "rent:Q",
        title="Monthly rent",
        axis=alt.Axis(format="$,.0f", tickCount=6),
        scale=alt.Scale(domain=[0, 6000], nice=False),
    )
    _y = alt.Y(
        "share:Q",
        title="Share that can afford it",
        axis=alt.Axis(format=".0%"),
        scale=alt.Scale(domain=[0, 1]),
    )
    _line = alt.Chart(_data).mark_line(color=PDF_COLOR, strokeWidth=2).encode(x=_x, y=_y)
    _pts = pd.DataFrame(
        {
            "rent": [float(rent.value), float(affordable_rent)],
            "share": [float(1 - income.cdf(rent.value * 12 / threshold.value)), share.value],
            "t": [
                f"${rent.value:,} a month: {1 - income.cdf(rent.value * 12 / threshold.value):.0%}",
                f"{share.value:.0%} can afford ${affordable_rent:,.0f}",
            ],
        }
    )
    _dots = alt.Chart(_pts).mark_point(filled=True, size=70, color="#222").encode(x=_x, y=_y)
    _text = alt.layer(
        *[
            alt.Chart(_pts.iloc[[i]])
            .mark_text(
                align="right" if _pts.rent.iloc[i] > 3500 else "left",
                dx=-8 if _pts.rent.iloc[i] > 3500 else 8,
                dy=dy,
                fontSize=11,
            )
            .encode(x=_x, y=_y, text="t:N")
            for i, dy in enumerate([-10, 16])
        ]
    )
    _chart = alt.layer(_line, _dots, _text).properties(
        width="container",
        height=280,
        title=[geography.value, "share that can afford each rent"],
    )
    mo.vstack(
        [
            mo.hstack([share], justify="start", wrap=True, gap=1),
            mo.md(
                f"""
    **{share.value:.0%}** of households can afford a rent up to
    **\\${affordable_rent:,.0f}** a month at a {threshold.value:.0%} threshold.
    The curve shows the same calculation for every rent: it starts near 100% for
    low rents and falls as the rent rises. The two dots are the rent chosen in
    the toggles and the rent found above.
    """
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Extra: rents are uncertain too

    The questions above fix one rent. The Census also counts how many renter
    households pay each gross rent, and we can fit those brackets the same way.
    Pairing a random household with a random rental unit asks a different
    question: how often does a random household's income cover a random unit's
    rent?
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
    return market_rent, rent_counts, rent_edges, rent_fit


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
def _(
    PDF_COLOR,
    alt,
    bracket_bars,
    geography,
    match_share,
    mo,
    np,
    pd,
    rent_counts,
    rent_edges,
    rent_fit,
):
    _xmax = 6000.0
    _dist = rent_fit.distribution
    _grid = np.linspace(1.0, _xmax, 400)
    with np.errstate(divide="ignore", invalid="ignore"):
        _density = np.nan_to_num(_dist.pdf(_grid) * 1000.0, posinf=np.nan)
    _x = alt.X(
        "x:Q",
        title="Monthly gross rent",
        axis=alt.Axis(format="$,.0f", tickCount=6),
        scale=alt.Scale(domain=[0, _xmax], nice=False),
    )
    _y = alt.Y(
        "density:Q",
        title="Share of renters per $1,000 of rent",
        axis=alt.Axis(format=".0%"),
    )
    _edges = np.asarray(rent_edges)
    _counts = np.asarray(rent_counts)
    _finite = np.isfinite(_edges[1:])
    _bars_data = pd.DataFrame(
        {
            "start": _edges[:-1][_finite],
            "end": _edges[1:][_finite],
            "density": _counts[_finite] / _counts.sum() / np.diff(_edges)[_finite] * 1000.0,
        }
    )
    _bars = (
        alt.Chart(_bars_data)
        .mark_bar(color="#4c78a8", opacity=0.45, binSpacing=0)
        .encode(
            x=alt.X(
                "start:Q",
                title="Monthly gross rent",
                axis=alt.Axis(format="$,.0f", tickCount=6),
                scale=alt.Scale(domain=[0, _xmax], nice=False),
            ),
            x2="end:Q",
            y=alt.Y(
                "density:Q",
                title="Share of renters per $1,000 of rent",
                axis=alt.Axis(format=".1%"),
            ),
            y2=alt.datum(0),
        )
    )
    _line = (
        alt.Chart(pd.DataFrame({"x": _grid, "density": _density}))
        .mark_line(color=PDF_COLOR, strokeWidth=2)
        .encode(x="x:Q", y="density:Q")
    )
    _chart = alt.layer(_bars, _line).properties(
        width="container",
        height=260,
        title=[geography.value, f"rent brackets and the fitted {type(_dist).__name__}"],
    )
    mo.vstack(
        [
            mo.md(
                f"""
    Rents were fitted with a {type(_dist).__name__} (`ks` = {rent_fit.ks:.3f}),
    the better of the two. If both the household and the unit are drawn at
    random, **{match_share:.1%}** of pairings are affordable. This answer is
    sampled, not exact.

    The fit leaves out part of the picture: Boston's rents have a cluster of low,
    subsidized rents that one smooth distribution does not capture. Rents above
    the chart's right edge are not drawn.
    """
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(
    affordable_rent,
    band,
    band_limit,
    can_afford,
    geography,
    mo,
    needed_income,
    persons,
    rent,
    share,
    threshold,
    under_band,
):
    mo.md(f"""
    ## Findings

    For **{geography.value}**, with the toggles as set above:

    - A rent of \\${rent.value:,} a month at a {threshold.value:.0%} threshold needs a
      yearly income of \\${needed_income:,.0f}. In the fitted distribution,
      about **{can_afford:.0%}** of households earn that much.
    - About **{under_band:.0%}** of households have an income at or below
      \\${band_limit:,.0f}, HUD's {band.value}% limit for a {persons.value}-person
      household.
    - A rent up to about \\${affordable_rent:,.0f} a month is affordable, at the
      same threshold, to {share.value:.0%} of households.

    These are figures from a fitted curve, not counts. Treat them as rough
    estimates, and read the assumptions below before relying on them.

    ## Assumptions and simplifications

    Everything above rests on these choices. Each one makes the answer simpler
    than reality.

    **About the data**

    - **One dataset, one period.** The incomes and rents are the Census Bureau's
      American Community Survey five-year estimates for 2019 to 2023, and the
      income limits are HUD's for fiscal year 2025. Dollars from different years
      are compared without adjusting for inflation.
    - **Survey estimates, no error bars.** ACS counts have sampling error. This
      notebook treats them as exact.
    - **Brackets, not households.** We only know how many households fall in each
      bracket, so everything inside a bracket is inferred.

    **About the fit**

    - **The shape is assumed.** We assume incomes follow a Gamma distribution. The
      curve is chosen to match the brackets, but the true shape within a bracket,
      and above the \\$200,000 top bracket, is a guess. Estimates near the edges
      of the data are the least certain.
    - **`ks` checks only the bracket edges.** It does not say how well the curve
      fits between them.
    - **Rents are fitted by one smooth curve**, which misses clusters such as low,
      subsidized rents.

    **About the questions**

    - **Incomes are for all households, rents are for renters.** The income table
      counts every household, owners included. Renters' incomes are typically
      lower, so these shares probably overstate who in the whole population is
      shopping for a rent.
    - **Income and rent are drawn independently** in the pairing extra. In practice
      households sort into units by what they can pay.
    - **A fixed share of income.** We treat the threshold as pre-tax income and
      ignore savings, debt, benefits and other costs. "Gross rent" includes
      utilities, while the rent slider is a plain rent.
    - **One HUD limit for everyone.** The Census table is not split by household
      size, so the chosen limit is compared with all households. HUD's limits are
      for the whole Boston metro area, not the chosen place.
    - **Households, not people.** A rent shared by roommates, or a household with
      several earners, counts as one income.
    """)
    return


if __name__ == "__main__":
    app.run()
