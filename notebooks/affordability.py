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
        .markdown pre, .markdown pre code { white-space: pre-wrap; word-break: break-word; }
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

    How many households can afford a given rent? This notebook answers that for
    Boston, Greater Boston and Massachusetts from a single public dataset, the
    Census Bureau's American Community Survey (ACS). The Census reports incomes
    only as counts of households in income brackets, so we first fit a smooth
    curve to those counts and then use the curve to answer questions about any
    rent. The calculations use the `distribution-algebra` library. Their code is
    hidden by default; the menu at the top right shows it.

    This is a small exploration of one dataset, not a housing study.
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
    geography = mo.ui.dropdown(GEOGRAPHIES, value="Boston city", label="Geography")
    rent = mo.ui.slider(500, 6000, step=50, value=2100, label="Monthly rent ($)", show_value=True)
    threshold = mo.ui.slider(
        0.2, 0.5, step=0.01, value=0.30, label="Rent-to-income threshold", show_value=True
    )
    return geography, rent, threshold


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The data

    The Census Bureau does not publish individual households' incomes. It
    publishes the number of households in each income bracket, for example how
    many earn between \$10,000 and \$15,000 a year. The table below shows those
    counts for the selected geography, and it is all the income data we start
    from.
    """)
    return


@app.cell(hide_code=True)
def _(bracket_table, geography, hud, medians, mo, sources):
    _geo = geography.value
    _medians = medians[medians.geography == _geo]
    _note = (
        "The Census also publishes its own estimate of the median household income for "
        f"this geography, \\${_medians.income_median.iloc[0]:,.0f}. It comes straight from the "
        "survey (table B19013) and is not computed here; later we compare it with the "
        "median of our fitted curve."
        if len(_medians)
        else "The Census publishes no single median for the five counties together."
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

    A common rule of thumb says that rent should take at most 30% of a
    household's income. Under that rule, each monthly rent needs a minimum yearly
    income of 12 × rent ÷ threshold. We ask three questions about it:

    1. What share of households earn at least the income that a given rent needs?
    2. What share of households fall below the income limits that HUD, the US
       Department of Housing and Urban Development, uses to define low-income
       households? HUD sets those limits as a percentage of the area median
       income (AMI), and they depend on household size.
    3. Turned around: what is the highest rent that a given share of households
       can afford?

    The Census counts answer these only at bracket edges. To answer for any rent,
    we first fit a smooth curve to the counts.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The controls

    Only three controls are needed. **Geography** sits with the data above and
    changes every fit and chart. **Monthly rent** and the **rent-to-income
    threshold** sit in Question 1. The threshold is the largest share of income
    that rent may take; 30% is a convention, not a law of nature. It also shapes
    Question 3 and the pairing extra. Questions 2 and 3 show every income limit and
    every share at once, so they need no controls of their own.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fitting a curve to the brackets

    We want a function that gives, for any income, the share of households
    earning less. We start from a family of curves with a few adjustable numbers,
    called parameters, and let the data choose them. Two families are tried. Both
    describe positive quantities with a long tail of large values, which suits
    incomes.

    - **Gamma**, with a shape $k$ and a scale $\theta$. Its mean is $k\theta$.
    - **Lognormal**: incomes whose logarithm follows a bell curve (a normal
      distribution) with mean $\mu$ and standard deviation $\sigma$.

    Their densities, which give the relative likelihood of each income $x$, are

    $$\text{Gamma:}\quad f(x) = \frac{x^{k-1} e^{-x/\theta}}{\Gamma(k)\,\theta^{k}}$$

    $$\text{Lognormal:}\quad f(x) = \frac{1}{x\,\sigma\sqrt{2\pi}}\, e^{-z^2/2}, \quad z = \frac{\ln x-\mu}{\sigma}$$

    **How the parameters are chosen.** Let $F$ be the share of households with
    income below $x$ under a candidate curve. A bracket from $a$ to $b$ should
    then hold a share $F(b)-F(a)$ of households. If bracket $j$ holds $n_j$
    households, the probability of seeing exactly the observed counts is
    proportional to
    $$\prod_j \bigl(F(b_j)-F(a_j)\bigr)^{n_j}.$$
    We pick the parameters that make this as large as possible. This is called
    maximum likelihood. The open-ended top bracket ("\$200,000 or more") has
    $b=\infty$ and $F(\infty)=1$.

    **How good is the fit.** The statistic `ks` (the Kolmogorov-Smirnov
    statistic) is the largest gap, over all bracket edges, between the share of
    households below that edge in the data and under the fitted curve. A value of
    0 would be a perfect match, and 0.016 means the curve is within 1.6
    percentage points of the data at every edge. It checks only the bracket
    edges, not the shape between them.

    The library does the fit in two calls:
    """)
    return


@app.cell(hide_code=True)
def _(bracket_data, geography):
    income_edges, income_counts = bracket_data(geography.value, "income")
    return income_counts, income_edges


@app.cell(hide_code=True)
def _(Gamma, Lognormal, income_counts, income_edges, mo):
    # Fit a Gamma and a Lognormal to the Census income brackets.
    income_fit = Gamma.fit_brackets(income_edges, income_counts)
    lognormal_fit = Lognormal.fit_brackets(income_edges, income_counts)
    income = income_fit.distribution
    mo.md(r"""
    ```python
    # Fit a Gamma and a Lognormal to the Census income brackets.
    income_fit = Gamma.fit_brackets(income_edges, income_counts)
    lognormal_fit = Lognormal.fit_brackets(income_edges, income_counts)
    income = income_fit.distribution
    ```
    """)
    return income, income_fit, lognormal_fit


@app.cell(hide_code=True)
def _(Gamma, alt, np, pd):
    SAMPLE_COLOR = "#4c78a8"
    GAMMA_COLOR = "#e45756"
    LOGNORMAL_COLOR = "#2a9d8f"
    MONEY = "$,.0f"

    def describe(dist) -> str:
        """Return the fitted curve's name and parameter values, as Markdown with math."""
        if isinstance(dist, Gamma):
            return (
                f"a Gamma curve with shape $k$ = {dist.shape:.2f} and scale $\\theta$ = "
                f"\\${dist.scale:,.0f} (mean $k\\theta$ = \\${dist.shape * dist.scale:,.0f})"
            )
        return (
            f"a Lognormal curve with $\\mu$ = {dist.normal_mean:.2f} and "
            f"$\\sigma$ = {dist.normal_var**0.5:.2f}"
        )

    def per_unit(dist, grid, unit):
        """Return the density of `dist` on `grid`, as a share per `unit` dollars."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nan_to_num(dist.pdf(grid) * unit, posinf=np.nan)

    def x_axis(field, title, xmax):
        """Return a dollar x axis over `0..xmax` for the given data field."""
        return alt.X(
            f"{field}:Q",
            title=title,
            axis=alt.Axis(format=MONEY, labelOverlap=True, tickCount=5),
            scale=alt.Scale(domain=[0, xmax], nice=False),
        )

    def fit_chart(title, edges, counts, curves, xmax, unit, xlabel, ylabel):
        """Return the Census bracket counts as bars, with the fitted curves drawn over them.

        Both are shown as the share of households per `unit` dollars, so that
        bars of different widths can be compared with the smooth curves. A legend
        names the bars and each curve. Brackets with no upper edge, or above
        `xmax`, are not drawn but are named in a note.
        """
        edges = np.asarray(edges, dtype=float)
        counts = np.asarray(counts, dtype=float)
        drawn = np.isfinite(edges[1:]) & (edges[1:] <= xmax)
        bars = pd.DataFrame(
            {
                "start": edges[:-1][drawn],
                "end": edges[1:][drawn],
                "density": counts[drawn] / counts.sum() / np.diff(edges)[drawn] * unit,
                "series": "Census count",
            }
        )
        grid = np.linspace(1.0, xmax, 400)
        lines = pd.concat(
            [
                pd.DataFrame({"x": grid, "density": per_unit(dist, grid, unit), "series": name})
                for name, dist, _ in curves
            ]
        )
        names = ["Census count", *[name for name, _, _ in curves]]
        colors = [SAMPLE_COLOR, *[color for _, _, color in curves]]
        color = alt.Color(
            "series:N",
            scale=alt.Scale(domain=names, range=colors),
            legend=alt.Legend(title=None, orient="bottom"),
        )
        y = alt.Y("density:Q", title=ylabel, axis=alt.Axis(format=".1%", tickCount=5))
        bar_layer = (
            alt.Chart(bars)
            .mark_bar(opacity=0.45, binSpacing=0)
            .encode(
                x=x_axis("start", xlabel, xmax),
                x2="end:Q",
                y=y,
                y2=alt.datum(0),
                color=color,
                tooltip=[
                    alt.Tooltip("start:Q", title="From", format=MONEY),
                    alt.Tooltip("end:Q", title="To", format=MONEY),
                    alt.Tooltip("density:Q", title="Share", format=".2%"),
                ],
            )
        )
        line_layer = (
            alt.Chart(lines)
            .mark_line(strokeWidth=2.5)
            .encode(x=x_axis("x", xlabel, xmax), y=y, color=color)
        )
        layers = [bar_layer, line_layer]
        hidden = ~drawn
        if hidden.any():
            share = counts[hidden].sum() / counts.sum()
            note = f"{share:.0%} are at \\${edges[:-1][hidden][0]:,.0f} or more (not drawn)"
            layers.append(
                alt.Chart(pd.DataFrame({"x": [xmax], "t": [note]}))
                .mark_text(align="right", baseline="middle", fontSize=11)
                .encode(x="x:Q", y=alt.value(12), text="t:N")
            )
        return alt.layer(*layers).properties(width="container", height=300, title=title)

    return (
        GAMMA_COLOR,
        LOGNORMAL_COLOR,
        MONEY,
        SAMPLE_COLOR,
        describe,
        fit_chart,
        per_unit,
        x_axis,
    )


@app.cell(hide_code=True)
def _(
    GAMMA_COLOR,
    LOGNORMAL_COLOR,
    describe,
    fit_chart,
    geography,
    income,
    income_counts,
    income_edges,
    income_fit,
    lognormal_fit,
    mo,
):
    _chart = fit_chart(
        [geography.value, "household income: Census counts and fitted curves"],
        income_edges,
        income_counts,
        [
            ("Gamma fit", income, GAMMA_COLOR),
            ("Lognormal fit", lognormal_fit.distribution, LOGNORMAL_COLOR),
        ],
        400_000.0,
        10_000.0,
        "Household income per year",
        "Share of households per $10,000",
    )
    mo.vstack(
        [
            mo.md(
                rf"""
    For the selected geography, maximum likelihood gives {describe(income)}, with
    `ks` = {income_fit.ks:.3f}. The Lognormal gives {describe(lognormal_fit.distribution)},
    with `ks` = {lognormal_fit.ks:.3f}. The Gamma matches the data better, so the rest of
    the notebook uses it.

    In the chart, the blue bars are the Census counts, drawn as the share of
    households per \$10,000 of income so that brackets of different widths can be
    compared. The red and green lines are the two fitted curves. The curve that
    follows the bars more closely fits better.

    As a check, the median of the fitted Gamma is \${income.median:,.0f}.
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

    A rent of $R$ dollars a month at threshold $t$ needs a yearly income of
    $12R/t$. The share of households that earn at least that much is the area
    under the fitted curve to the right of $12R/t$. `distribution-algebra`
    computes it exactly from the fitted Gamma. Move the controls to see how the
    answer changes.
    """)
    return


@app.cell(hide_code=True)
def _(hud, rent, threshold):
    # Plain numbers for the calculations below, taken from the controls and tables.
    monthly_rent = rent.value
    max_rent_share = threshold.value
    hud_limits = hud.limit.to_numpy()
    shares = [round(0.05 + 0.01 * i, 2) for i in range(91)]
    return hud_limits, max_rent_share, monthly_rent, shares


@app.cell(hide_code=True)
def _(P, income, max_rent_share, mo, monthly_rent):
    # The income this rent needs, and the share of households that earn at least that.
    needed_income = monthly_rent * 12 / max_rent_share
    can_afford = P(income > needed_income)
    mo.md(r"""
    ```python
    # The income this rent needs, and the share of households that earn at least that.
    needed_income = monthly_rent * 12 / max_rent_share
    can_afford = P(income > needed_income)
    ```
    """)
    return can_afford, needed_income


@app.cell(hide_code=True)
def _(
    GAMMA_COLOR,
    alt,
    can_afford,
    geography,
    income,
    mo,
    needed_income,
    np,
    pd,
    per_unit,
    rent,
    threshold,
    x_axis,
):
    _xmax = max(400_000.0, needed_income * 1.5)
    _grid = np.linspace(1.0, _xmax, 400)
    _curve = pd.DataFrame({"x": _grid, "density": per_unit(income, _grid, 10_000.0)})
    _tail = _curve[_curve.x >= needed_income]
    _x = x_axis("x", "Household income per year", _xmax)
    _y = alt.Y(
        "density:Q",
        title="Share of households per $10,000",
        axis=alt.Axis(format=".1%", tickCount=5),
    )
    _flip = needed_income > _xmax * 0.55
    _labels = alt.layer(
        *[
            alt.Chart(pd.DataFrame({"x": [needed_income], "t": [text]}))
            .mark_text(
                align="right" if _flip else "left",
                dx=-5 if _flip else 5,
                baseline="top",
                fontSize=size,
                fontWeight=weight,
            )
            .encode(x="x:Q", y=alt.value(y), text="t:N")
            for text, y, size, weight in [
                (f"needs ${needed_income:,.0f} a year", 6, 12, "bold"),
                (f"{can_afford:.1%} earn at least this", 24, 11, "normal"),
            ]
        ]
    )
    _chart = alt.layer(
        alt.Chart(_tail)
        .mark_area(color=GAMMA_COLOR, opacity=0.35)
        .encode(x=_x, y=_y, y2=alt.datum(0)),
        alt.Chart(_curve).mark_line(color=GAMMA_COLOR, strokeWidth=2.5).encode(x=_x, y=_y),
        alt.Chart(pd.DataFrame({"x": [needed_income]}))
        .mark_rule(color="#222", strokeWidth=2)
        .encode(x="x:Q"),
        _labels,
    ).properties(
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
    an income of **\\${needed_income:,.0f}** a year. In the fitted curve,
    **{can_afford:.1%}** of households earn that much or more. That is the shaded
    area under the curve, to the right of the black line.
    """
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 2: how many households fall below HUD's income limits?

    HUD publishes income limits for the Boston metro area. Each limit is a
    percentage of the area median income (AMI), 30%, 50% or 80%, for a household
    of a given size, from one person to eight. The question is how many
    households in the selected geography have an income at or below each limit.
    For a limit $L$ that is $F(L)$, the fitted curve's cumulative share, which
    the library computes with `cdf`. The chart shows all 24 limits at once.
    """)
    return


@app.cell(hide_code=True)
def _(hud, hud_limits, income, mo):
    # The share of households at or below each HUD income limit.
    share_below_limit = income.cdf(hud_limits)
    hud_shares = hud.assign(share=share_below_limit)
    mo.md(r"""
    ```python
    # The share of households at or below each HUD income limit.
    share_below_limit = income.cdf(hud_limits)
    ```
    """)
    return (hud_shares,)


@app.cell(hide_code=True)
def _(alt, geography, hud_shares, mo):
    _data = hud_shares.assign(
        band=hud_shares.ami_share.map(lambda s: f"{s}% of AMI"),
        label=hud_shares.share.map(lambda s: f"{s:.0%}"),
    )
    _order = ["30% of AMI", "50% of AMI", "80% of AMI"]
    _color = alt.Color(
        "band:N",
        scale=alt.Scale(domain=_order, range=["#4c78a8", "#f58518", "#e45756"]),
        legend=alt.Legend(title="HUD income limit", orient="bottom"),
    )
    _x = alt.X(
        "persons:Q",
        title="Household size (persons)",
        axis=alt.Axis(values=list(range(1, 9)), format="d"),
        scale=alt.Scale(domain=[0.7, 8.3]),
    )
    _y = alt.Y(
        "share:Q",
        title="Share of households at or below the limit",
        axis=alt.Axis(format=".0%"),
        scale=alt.Scale(domain=[0, 1]),
    )
    _base = alt.Chart(_data).encode(x=_x, y=_y, color=_color)
    _chart = alt.layer(
        _base.mark_line(strokeWidth=2),
        _base.mark_point(filled=True, size=40).encode(
            tooltip=[
                alt.Tooltip("band:N", title="Band"),
                alt.Tooltip("persons:Q", title="Household size"),
                alt.Tooltip("limit:Q", title="Income limit", format="$,.0f"),
                alt.Tooltip("share:Q", title="Share at or below", format=".1%"),
            ]
        ),
        _base.mark_text(dy=-11, fontSize=10).encode(text="label:N"),
    ).properties(
        width="container",
        height=320,
        title=[geography.value, "households at or below each HUD income limit"],
    )
    _example = hud_shares[(hud_shares.ami_share == 80) & (hud_shares.persons == 4)].iloc[0]
    _ami = hud_shares.median_income.iloc[0]
    mo.vstack(
        [
            mo.md(
                f"""
    Each line is one HUD band, and each dot is one household size. The height of a
    dot is the share of all households in the selected geography whose income is
    at or below that limit. For example, HUD's 80% limit for a four-person
    household is **\\${_example.limit:,.0f}** (80% of the area median income of
    \\${_ami:,}), and **{_example.share:.1%}** of households are at or below it.
    Limits rise with household size, so every line rises. Hover over a dot to see
    its dollar limit.

    The Census income table is not split by household size, so every limit is
    compared with all households, whatever their size.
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
    afford a rent, those households must earn at least the income that is
    exceeded by exactly $s$ of households. That is the $(1-s)$ quantile of the
    fitted curve, which the library computes with `quantile`. The affordable rent
    is the threshold times that income, divided by 12 to get a monthly figure.
    The chart does this for every share from 5% to 95%.
    """)
    return


@app.cell(hide_code=True)
def _(income, max_rent_share, mo, shares):
    # The highest rent that each share of households can afford.
    affordable_rents = [income.quantile(1 - s) * max_rent_share / 12 for s in shares]
    mo.md(r"""
    ```python
    # The highest rent that each share of households can afford.
    affordable_rents = [income.quantile(1 - s) * max_rent_share / 12 for s in shares]
    ```
    """)
    return (affordable_rents,)


@app.cell(hide_code=True)
def _(
    GAMMA_COLOR,
    affordable_rents,
    alt,
    can_afford,
    geography,
    mo,
    pd,
    rent,
    shares,
    threshold,
):
    _data = pd.DataFrame({"share": shares, "rent": [float(r) for r in affordable_rents]})
    _marks = _data[_data.share.round(2).isin([0.10, 0.25, 0.50, 0.75, 0.90])].assign(
        t=lambda d: d.apply(lambda r: f"{r.share:.0%}: ${r.rent:,.0f}", axis=1)
    )
    _top = _data.rent.max()
    _x = alt.X(
        "share:Q",
        title="Share of households that can afford the rent",
        axis=alt.Axis(format=".0%", tickCount=10),
        scale=alt.Scale(domain=[0.05, 0.95], nice=False),
    )
    _y = alt.Y(
        "rent:Q",
        title="Highest affordable monthly rent",
        axis=alt.Axis(format="$,.0f"),
        scale=alt.Scale(domain=[0, max(_top, rent.value) * 1.1]),
    )
    _line = alt.Chart(_data).mark_line(color=GAMMA_COLOR, strokeWidth=2.5).encode(x=_x, y=_y)
    _dots = alt.Chart(_marks).mark_point(filled=True, size=60, color="#222").encode(x=_x, y=_y)
    _dot_labels = (
        alt.Chart(_marks)
        .mark_text(align="left", dx=7, dy=-7, fontSize=11)
        .encode(x=_x, y=_y, text="t:N")
    )
    _yours = (
        alt.Chart(pd.DataFrame({"rent": [float(rent.value)]}))
        .mark_rule(strokeDash=[5, 4], color="#222")
        .encode(y="rent:Q")
    )
    _yours_label = (
        alt.Chart(
            pd.DataFrame(
                {
                    "share": [0.95],
                    "rent": [float(rent.value)],
                    "t": [f"${rent.value:,} (Question 1): {can_afford:.0%} can afford it"],
                }
            )
        )
        .mark_text(align="right", dy=-6, fontSize=11, fontWeight="bold")
        .encode(x=_x, y=_y, text="t:N")
    )
    _chart = alt.layer(_line, _yours, _yours_label, _dots, _dot_labels).properties(
        width="container",
        height=320,
        title=[geography.value, f"affordable rent at a {threshold.value:.0%} threshold"],
    )
    mo.vstack(
        [
            mo.md(
                f"""
    Read the chart from the bottom: pick a share of households on the horizontal
    axis, and the curve gives the highest monthly rent that this share can afford
    at a {threshold.value:.0%} threshold. The more households we want to cover, the
    lower the rent. The dots mark 10%, 25%, 50%, 75% and 90% of households. The
    dashed line is the rent chosen in Question 1, \\${rent.value:,}, where it meets the
    curve is the share of households that can afford it, {can_afford:.0%}.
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
    households pay each gross rent (rent plus utilities), and we can fit those
    brackets the same way, keeping whichever of the Gamma and Lognormal curves
    fits better. We can then pair a random household with a random rental unit
    and ask how often the household's income covers the unit's rent.
    """)
    return


@app.cell(hide_code=True)
def _(bracket_data, geography):
    rent_edges, rent_counts = bracket_data(geography.value, "rent")
    return rent_counts, rent_edges


@app.cell(hide_code=True)
def _(Gamma, Lognormal, mo, rent_counts, rent_edges):
    # Fit the Census gross-rent brackets the same way, and keep the better fit.
    rent_fits = [
        Gamma.fit_brackets(rent_edges, rent_counts),
        Lognormal.fit_brackets(rent_edges, rent_counts),
    ]
    rent_fit = min(rent_fits, key=lambda fit: fit.ks)
    market_rent = rent_fit.distribution
    mo.md(r"""
    ```python
    # Fit the Census gross-rent brackets the same way, and keep the better fit.
    rent_fits = [
        Gamma.fit_brackets(rent_edges, rent_counts),
        Lognormal.fit_brackets(rent_edges, rent_counts),
    ]
    rent_fit = min(rent_fits, key=lambda fit: fit.ks)
    market_rent = rent_fit.distribution
    ```
    """)
    return market_rent, rent_fit


@app.cell(hide_code=True)
def _(P, config_context, income, market_rent, max_rent_share, mo):
    # Draw a household income and a rent at random and compare them. The draws are
    # sampled, with a fixed seed so the answer repeats.
    with config_context(rng=0, sample_size=50_000):
        match_share = P(income / market_rent > 12 / max_rent_share)
    mo.md(r"""
    ```python
    # Draw a household income and a rent at random and compare them. The draws are
    # sampled, with a fixed seed so the answer repeats.
    with config_context(rng=0, sample_size=50_000):
        match_share = P(income / market_rent > 12 / max_rent_share)
    ```
    """)
    return (match_share,)


@app.cell(hide_code=True)
def _(
    GAMMA_COLOR,
    describe,
    fit_chart,
    geography,
    match_share,
    mo,
    rent_counts,
    rent_edges,
    rent_fit,
):
    _dist = rent_fit.distribution
    _chart = fit_chart(
        [geography.value, "monthly gross rent: Census counts and fitted curve"],
        rent_edges,
        rent_counts,
        [(f"{type(_dist).__name__} fit", _dist, GAMMA_COLOR)],
        6000.0,
        1000.0,
        "Monthly gross rent",
        "Share of renter households per $1,000",
    )
    mo.vstack(
        [
            mo.md(
                f"""
    The better fit for rents is {describe(_dist)}, with `ks` = {rent_fit.ks:.3f}.
    If both the household and the unit are drawn at random, **{match_share:.1%}** of
    pairings are affordable at the chosen threshold. This answer is sampled, not
    exact.

    The fit leaves out part of the picture. Boston's rents include a cluster of low,
    subsidized rents, which one smooth curve does not capture.
    """
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(
    can_afford,
    geography,
    hud_shares,
    income,
    mo,
    needed_income,
    rent,
    threshold,
):
    _pick = hud_shares[hud_shares.persons == 4].set_index("ami_share")
    mo.md(f"""
    ## Findings

    For **{geography.value}**, with the controls as set above:

    - A rent of \\${rent.value:,} a month at a {threshold.value:.0%} threshold needs a
      yearly income of \\${needed_income:,.0f}. In the fitted curve, about
      **{can_afford:.0%}** of households earn that much.
    - Under HUD's limits for a four-person household, about
      **{_pick.share[30]:.0%}**, **{_pick.share[50]:.0%}** and **{_pick.share[80]:.0%}**
      of households are at or below the 30%, 50% and 80% limits.
    - Half of households can afford a monthly rent of about
      \\${income.quantile(0.5) * threshold.value / 12:,.0f} at the same threshold,
      which is the rent that the median income supports.

    These figures come from a fitted curve, not from direct counts, so treat them
    as rough estimates, and read the assumptions below before relying on them.

    ## Assumptions and simplifications

    Everything above rests on the choices below, and each one makes the answer
    simpler than reality.

    **About the data**

    - **One dataset, one period.** The incomes and rents are the Census Bureau's
      American Community Survey five-year estimates for 2019 to 2023, and the
      income limits are HUD's for fiscal year 2025. Dollars from different years
      are compared without adjusting for inflation.
    - **Survey estimates without error bars.** ACS counts have sampling error, and
      this notebook treats them as exact.
    - **Brackets, not households.** We know only how many households fall in each
      bracket, so everything inside a bracket is inferred.

    **About the fit**

    - **The shape is assumed.** We assume that incomes follow a Gamma curve. The
      parameters are chosen to match the brackets, but the true shape inside a
      bracket, and above the \\$200,000 top bracket, is a guess. Estimates near the
      edges of the data are the least certain.
    - **`ks` checks only the bracket edges.** It does not say how well the curve
      fits between them.
    - **One smooth curve for rents.** It misses clusters such as low, subsidized
      rents.

    **About the questions**

    - **Incomes are for all households, and rents are for renters.** The income
      table counts every household, owners included. Renters' incomes are
      typically lower, so these shares probably overstate how many renters can
      afford a given rent.
    - **Income and rent are drawn independently** in the pairing extra. In
      practice, households sort into units by what they can pay.
    - **A fixed share of income.** The threshold is applied to income before
      taxes, and savings, debts, benefits and other costs are ignored. The
      Census's gross rent includes utilities, while the rent control above is a
      plain rent.
    - **One set of HUD limits for every household.** The Census table is not split
      by household size, so each limit is compared with all households. HUD's
      limits are for the whole Boston metro area, not for the selected geography.
    - **Households, not people.** A rent shared by roommates, or a household with
      several earners, counts as one income.
    """)
    return


if __name__ == "__main__":
    app.run()
