#!/usr/bin/env python3
"""Draw the figures on the "Who can afford the rent?" docs page.

Reads the Census and HUD tables in `data/affordability/`, fits the household
income brackets of each geography with the library, and draws one figure for
each question. With `--numbers` it prints the figures quoted on the page
instead. Run `just affordability-plots` to redraw the figures into
docs/assets/affordability/.
"""

import sys
from math import inf
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from distribution_algebra import Gamma, Lognormal, Mixture, Normal, P, config_context

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "affordability"
OUT = ROOT / "docs" / "assets" / "affordability"

FIVE_COUNTIES = ["Suffolk County", "Middlesex County", "Norfolk County", "Essex County", "Plymouth County"]
GEOGRAPHIES = ["Boston city", "Five-county region", "Massachusetts"]
# The two families that fit each geography's rents best, one for each cluster.
RENT_FAMILIES = {
    "Boston city": [Lognormal, Lognormal],
    "Five-county region": [Gamma, Lognormal],
    "Massachusetts": [Normal, Gamma],
}
THRESHOLD = 0.30
RENT = 2100

# Colors match scripts/make_distribution_plots.py.
INK = "#1d2433"
PAPER = "#fbfaf6"
MUTED = "#5b6170"
HAIRLINE = "#e4e1d8"
COLORS = {"Boston city": "#0072b2", "Five-county region": "#d55e00", "Massachusetts": "#009e73"}
LOGNORMAL = "#6a3d9a"
BARS = "#b8bdc9"

plt.rcParams.update(
    {
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

brackets = pd.read_csv(DATA / "brackets.csv")
hud = pd.read_csv(DATA / "hud_limits.csv")


def bracket_data(geography: str, kind: str) -> tuple[list[float], list[float]]:
    """Return the bracket edges and household counts of a geography (the five-county region is the sum of five counties)."""
    names = FIVE_COUNTIES if geography == "Five-county region" else [geography]
    rows = brackets[brackets.geography.isin(names) & (brackets.kind == kind)]
    rows = rows.groupby(["lower", "upper"], dropna=False, as_index=False).households.sum().sort_values("lower")
    return [0.0, *rows.upper.fillna(inf).tolist()], rows.households.tolist()


def style(ax: plt.Axes) -> None:
    """Give an axis the page's look."""
    ax.set_facecolor(PAPER)
    ax.grid(axis="y", color=HAIRLINE, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure as `name`.png."""
    fig.patch.set_facecolor(PAPER)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor=PAPER, dpi=150, metadata={"Software": None})
    plt.close(fig)


def fits() -> dict[str, dict]:
    """Fit each geography's income and rent brackets.

    Incomes get a Gamma and a Lognormal. Rents get a single Gamma, a single
    Lognormal, and a two-component mixture with a family for each cluster.
    """
    result = {}
    for geo in GEOGRAPHIES:
        ie, ic = bracket_data(geo, "income")
        re_, rc = bracket_data(geo, "rent")
        result[geo] = {
            "income_edges": ie,
            "income_counts": ic,
            "rent_edges": re_,
            "rent_counts": rc,
            "gamma": Gamma.fit_brackets(ie, ic),
            "lognormal": Lognormal.fit_brackets(ie, ic),
            "rent_gamma": Gamma.fit_brackets(re_, rc),
            "rent_lognormal": Lognormal.fit_brackets(re_, rc),
            "rent_mixture": Mixture.fit_brackets(re_, rc, RENT_FAMILIES[geo]),
        }
    return result


def money(v: float, _: object = None) -> str:
    """Format a dollar amount for an axis."""
    return f"${v:,.0f}"


def percent(v: float, _: object = None) -> str:
    """Format a share for an axis."""
    return f"{v:.0%}"


def mark_top_bracket(ax: plt.Axes, edges: list[float], counts: list[float], xmax: float, what: str) -> None:
    """Hatch the stretch of the axis that the open-ended top bracket covers, and say what it holds."""
    low = edges[-2]
    share = counts[-1] / sum(counts)
    ax.axvspan(low, xmax, facecolor="none", edgecolor=MUTED, hatch="///", linewidth=0, alpha=0.5)
    ax.text(
        (low + xmax) / 2,
        0.6,
        f"Top bracket: \\${low:,.0f} or more\n{share:.1%} of {what}\nnot drawn: it has no upper edge",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="center",
        fontsize=8,
        color=INK,
        bbox={"facecolor": PAPER, "edgecolor": MUTED, "boxstyle": "round,pad=0.4"},
    )


def counts_panel(ax: plt.Axes, edges: list[float], counts: list[float], xmax: float, unit: float) -> None:
    """Draw bracket counts as bars of share per `unit` dollars, up to the top bracket."""
    e = np.array(edges)
    c = np.array(counts)
    drawn = np.isfinite(e[1:]) & (e[1:] <= xmax)
    density = c[drawn] / c.sum() / np.diff(e)[drawn] * unit
    ax.bar(e[:-1][drawn], density, width=np.diff(e)[drawn], align="edge", color=BARS, label="Census counts")


def draw_fits(data: dict[str, dict]) -> None:
    """Draw the Census income counts with the fitted curves, one panel per geography, stacked."""
    fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    xmax, unit = 400_000.0, 10_000.0
    grid = np.linspace(1.0, xmax, 400)
    for ax, geo in zip(axes, GEOGRAPHIES, strict=True):
        style(ax)
        d = data[geo]
        counts_panel(ax, d["income_edges"], d["income_counts"], xmax, unit)
        ax.plot(grid, d["gamma"].distribution.pdf(grid) * unit, color=COLORS[geo], lw=2, label="Gamma")
        ax.plot(grid, d["lognormal"].distribution.pdf(grid) * unit, color=LOGNORMAL, lw=1.6, ls="--", label="Lognormal")
        mark_top_bracket(ax, d["income_edges"], d["income_counts"], xmax, "households")
        ax.set_title(geo, fontsize=10, loc="left")
        ax.set_xlim(0, xmax)
        ax.set_ylabel("Share of households\nper $10,000", fontsize=9)
        ax.yaxis.set_major_formatter(percent)
        ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.95))
    axes[-1].xaxis.set_major_formatter(money)
    axes[-1].set_xlabel("Household income per year", fontsize=9)
    save(fig, "income-fits")


def draw_share_by_rent(data: dict[str, dict]) -> None:
    """Draw the share that can afford each rent, and each geography's gap to Massachusetts."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, height_ratios=[3, 2])
    rents = np.linspace(500, 6000, 200)
    shares = {geo: 1 - data[geo]["gamma"].distribution.cdf(rents * 12 / THRESHOLD) for geo in GEOGRAPHIES}
    for ax in (top, bottom):
        style(ax)
        ax.axvline(RENT, color=MUTED, ls=":", lw=1.2)
    for geo in GEOGRAPHIES:
        top.plot(rents, shares[geo], color=COLORS[geo], lw=2, label=geo)
        if geo != "Massachusetts":
            bottom.plot(rents, (shares[geo] - shares["Massachusetts"]) * 100, color=COLORS[geo], lw=2, label=geo)
    top.text(RENT + 60, 0.93, f"\\${RENT:,}", fontsize=9, color=MUTED)
    top.set_ylim(0, 1)
    top.yaxis.set_major_formatter(percent)
    top.set_ylabel("Share of households that can afford it", fontsize=9)
    top.legend(frameon=False, fontsize=9)
    bottom.axhline(0, color=COLORS["Massachusetts"], lw=2, label="Massachusetts")
    bottom.set_ylabel("Gap to Massachusetts\n(percentage points)", fontsize=9)
    bottom.legend(frameon=False, fontsize=8, loc="lower right", ncols=3)
    bottom.set_xlim(500, 6000)
    bottom.xaxis.set_major_formatter(money)
    bottom.set_xlabel("Monthly rent", fontsize=9)
    save(fig, "share-by-rent")


def draw_hud(data: dict[str, dict]) -> None:
    """Draw each geography's cumulative income share, with HUD's limits as bands behind it."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    style(ax)
    bands = {30: "#cfe3f1", 50: "#f6dcc4", 80: "#d4ecdf"}
    for band, color in bands.items():
        rows = hud[hud.ami_share == band]
        low, high = rows.limit.min(), rows.limit.max()
        ax.axvspan(low, high, color=color, alpha=0.8, linewidth=0)
        ax.text((low + high) / 2, 1.015, f"{band}% of AMI", ha="center", va="bottom", fontsize=8, color=INK)
    grid = np.linspace(0, 260_000, 400)
    for geo in GEOGRAPHIES:
        income = data[geo]["gamma"].distribution
        ax.plot(grid, income.cdf(grid), color=COLORS[geo], lw=2.2, label=geo)
        for band in bands:
            limit = hud[(hud.ami_share == band) & (hud.persons == 4)].limit.iloc[0]
            ax.plot(limit, float(income.cdf(limit)), "o", color=COLORS[geo], ms=5, mec="white")
    ax.set_xlim(0, 260_000)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(money)
    ax.yaxis.set_major_formatter(percent)
    ax.set_xlabel("Household income per year", fontsize=9)
    ax.set_ylabel("Share of households at or below it", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "hud-limits")


def draw_rent_by_share(data: dict[str, dict]) -> None:
    """Draw the highest affordable rent for chosen shares of households, one row per share."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    style(ax)
    ax.grid(axis="x", color=HAIRLINE, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    levels = [0.9, 0.75, 0.5, 0.25, 0.1]
    for row, share in enumerate(levels):
        rents = {
            geo: float(data[geo]["gamma"].distribution.quantile(1 - share)) * THRESHOLD / 12 for geo in GEOGRAPHIES
        }
        ax.plot([min(rents.values()), max(rents.values())], [row, row], color=MUTED, lw=1.5, zorder=1)
        for geo, rent in rents.items():
            ax.plot(rent, row, "o", color=COLORS[geo], ms=8, mec="white", zorder=2, label=geo if row == 0 else None)
        ax.text(max(rents.values()) * 1.06, row, f"\\${min(rents.values()):,.0f} to \\${max(rents.values()):,.0f}", va="center", fontsize=8)
    ax.axvline(RENT, color=MUTED, ls=":", lw=1.2)
    ax.text(RENT * 1.02, 4.45, f"\\${RENT:,}", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(250, 14_000)
    ax.set_xticks([300, 500, 1000, 2000, 4000, 8000], ["\\$300", "\\$500", "\\$1,000", "\\$2,000", "\\$4,000", "\\$8,000"])
    ax.minorticks_off()
    ax.set_yticks(range(len(levels)), [f"{s:.0%} of households" for s in levels])
    ax.set_ylim(-0.6, 4.7)
    ax.set_xlabel("Highest affordable monthly rent (log scale)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "rent-by-share")


def draw_rent_fits(data: dict[str, dict]) -> None:
    """Draw the Census gross-rent counts with a single Gamma and a two-component mixture, stacked."""
    fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    xmax, unit = 5000.0, 1000.0
    grid = np.linspace(1.0, xmax, 400)
    for ax, geo in zip(axes, GEOGRAPHIES, strict=True):
        style(ax)
        d = data[geo]
        counts_panel(ax, d["rent_edges"], d["rent_counts"], xmax, unit)
        mixture = d["rent_mixture"].distribution
        for weight, part in zip(mixture.weights, mixture.components, strict=True):
            ax.fill_between(grid, 0, float(weight) * part.pdf(grid) * unit, color=COLORS[geo], alpha=0.15, linewidth=0)
        ax.plot(grid, d["rent_gamma"].distribution.pdf(grid) * unit, color=LOGNORMAL, lw=1.6, ls="--", label="One Gamma")
        ax.plot(grid, mixture.pdf(grid) * unit, color=COLORS[geo], lw=2.2, label="Mixture of two clusters")
        mark_top_bracket(ax, d["rent_edges"], d["rent_counts"], xmax, "renter households")
        ax.set_title(geo, fontsize=10, loc="left")
        ax.set_xlim(0, xmax)
        ax.set_ylabel("Share of renter households\nper $1,000", fontsize=9)
        ax.yaxis.set_major_formatter(percent)
        ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.95))
    axes[-1].xaxis.set_major_formatter(money)
    axes[-1].set_xlabel("Monthly gross rent", fontsize=9)
    save(fig, "rent-fits")


def draw_units(data: dict[str, dict]) -> None:
    """Draw the share of rental units a household can afford, at each income."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    style(ax)
    grid = np.linspace(10_000, 260_000, 300)
    for geo in GEOGRAPHIES:
        rent = data[geo]["rent_mixture"].distribution
        ax.plot(grid, rent.cdf(grid * THRESHOLD / 12), color=COLORS[geo], lw=2.2, label=geo)
        for band in (30, 50, 80):
            limit = hud[(hud.ami_share == band) & (hud.persons == 4)].limit.iloc[0]
            ax.plot(limit, float(rent.cdf(limit * THRESHOLD / 12)), "o", color=COLORS[geo], ms=5, mec="white")
    for band in (30, 50, 80):
        limit = hud[(hud.ami_share == band) & (hud.persons == 4)].limit.iloc[0]
        ax.axvline(limit, color=MUTED, ls=":", lw=1)
        ax.text(limit + 1500, 0.02, f"{band}% of AMI\n(four persons)", fontsize=8, color=MUTED)
    ax.set_xlim(10_000, 260_000)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(money)
    ax.yaxis.set_major_formatter(percent)
    ax.set_xlabel("Household income per year", fontsize=9)
    ax.set_ylabel("Share of rental units it can afford", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "units-affordable")


def numbers(data: dict[str, dict]) -> None:
    """Print the figures quoted on the page."""
    medians = pd.read_csv(DATA / "medians.csv").set_index("geography")
    for geo in GEOGRAPHIES:
        d = data[geo]
        g, ln = d["gamma"], d["lognormal"]
        income = g.distribution
        print(f"== {geo}")
        print(f"households {sum(d['income_counts']):,.0f}; renter households {sum(d['rent_counts']):,.0f}")
        print(f"top income bracket share {d['income_counts'][-1] / sum(d['income_counts']):.1%}; top rent bracket from {d['rent_edges'][-2]:,.0f}: {d['rent_counts'][-1] / sum(d['rent_counts']):.1%}")
        if geo in medians.index:
            print(f"census median income {medians.income_median[geo]:,.0f}; median rent {medians.rent_median[geo]:,.0f}")
        print(f"gamma shape {income.shape:.2f} scale {income.scale:,.0f} mean {income.mean:,.0f} ks {g.ks:.3f} median {income.median:,.0f}")
        ld = ln.distribution
        print(f"lognormal mu {ld.normal_mean:.2f} sigma {ld.normal_var**0.5:.2f} ks {ln.ks:.3f}")
        for r in [1500, RENT, 3000, 4000]:
            print(f"  rent {r}: need {r * 12 / THRESHOLD:,.0f}, can afford {P(income > r * 12 / THRESHOLD):.1%}")
        for band in [30, 50, 80]:
            row = hud[(hud.ami_share == band) & (hud.persons == 4)].iloc[0]
            print(f"  hud {band}% 4p limit {row.limit:,} share {float(income.cdf(row.limit)):.1%}")
        for s in [0.1, 0.25, 0.5, 0.75, 0.9]:
            print(f"  share {s:.0%}: rent {float(income.quantile(1 - s)) * THRESHOLD / 12:,.0f}")
        rg, rl, rm = d["rent_gamma"], d["rent_lognormal"], d["rent_mixture"]
        mix = rm.distribution
        print(f"rent mixture families {[type(c).__name__ for c in mix.components]}; log-likelihood {rm.log_likelihood:,.0f}")
        print(f"rent ks: gamma {rg.ks:.3f} lognormal {rl.ks:.3f} mixture {rm.ks:.3f}")
        for w, part in zip(mix.weights, mix.components, strict=True):
            print(f"  component weight {float(w):.1%} median {part.median:,.0f} mean {part.mean:,.0f}")
        print(f"mixture median rent {mix.median:,.0f}; units under 1000: {float(mix.cdf(1000)):.1%}; under 1500: {float(mix.cdf(1500)):.1%}; under 2100: {float(mix.cdf(2100)):.1%}")
        for band in [30, 50, 80]:
            row = hud[(hud.ami_share == band) & (hud.persons == 4)].iloc[0]
            print(f"  units affordable at {band}% AMI limit {row.limit:,}: {float(mix.cdf(row.limit * THRESHOLD / 12)):.1%} (max rent {row.limit * THRESHOLD / 12:,.0f})")
        with config_context(rng=0, sample_size=400_000):
            print(f"pairing affordable, one Gamma {P(income / rg.distribution > 12 / THRESHOLD):.1%}; mixture {P(income / mix > 12 / THRESHOLD):.1%}")
            for i, part in enumerate(mix.components):
                print(f"  vs component {i} (median {part.median:,.0f}): {P(income / part > 12 / THRESHOLD):.1%}")


if __name__ == "__main__":
    all_fits = fits()
    if "--numbers" in sys.argv:
        numbers(all_fits)
    else:
        draw_fits(all_fits)
        draw_share_by_rent(all_fits)
        draw_hud(all_fits)
        draw_rent_by_share(all_fits)
        draw_rent_fits(all_fits)
        draw_units(all_fits)
