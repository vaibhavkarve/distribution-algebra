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

from distribution_algebra import Gamma, Lognormal, P, config_context

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "affordability"
OUT = ROOT / "docs" / "assets" / "affordability"

FIVE_COUNTIES = ["Suffolk County", "Middlesex County", "Norfolk County", "Essex County", "Plymouth County"]
GEOGRAPHIES = ["Boston city", "Greater Boston", "Massachusetts"]
THRESHOLD = 0.30
RENT = 2100

# Colors match scripts/make_distribution_plots.py.
INK = "#1d2433"
PAPER = "#fbfaf6"
MUTED = "#5b6170"
HAIRLINE = "#e4e1d8"
COLORS = {"Boston city": "#0072b2", "Greater Boston": "#d55e00", "Massachusetts": "#009e73"}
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
    """Return the bracket edges and household counts of a geography (Greater Boston is five counties)."""
    names = FIVE_COUNTIES if geography == "Greater Boston" else [geography]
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
    """Fit Gamma and Lognormal to each geography's income and rent brackets."""
    result = {}
    for geo in GEOGRAPHIES:
        ie, ic = bracket_data(geo, "income")
        re_, rc = bracket_data(geo, "rent")
        rent_fits = [Gamma.fit_brackets(re_, rc), Lognormal.fit_brackets(re_, rc)]
        result[geo] = {
            "income_edges": ie,
            "income_counts": ic,
            "rent_edges": re_,
            "rent_counts": rc,
            "gamma": Gamma.fit_brackets(ie, ic),
            "lognormal": Lognormal.fit_brackets(ie, ic),
            "rent": min(rent_fits, key=lambda fit: fit.ks),
        }
    return result


def draw_fits(data: dict[str, dict]) -> None:
    """Draw the Census income counts with the fitted curves, one panel per geography."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    xmax, unit = 400_000.0, 10_000.0
    grid = np.linspace(1.0, xmax, 400)
    for ax, geo in zip(axes, GEOGRAPHIES, strict=True):
        style(ax)
        d = data[geo]
        edges = np.array(d["income_edges"])
        counts = np.array(d["income_counts"])
        drawn = np.isfinite(edges[1:]) & (edges[1:] <= xmax)
        density = counts[drawn] / counts.sum() / np.diff(edges)[drawn] * unit
        ax.bar(edges[:-1][drawn], density, width=np.diff(edges)[drawn], align="edge", color=BARS, label="Census counts")
        ax.plot(grid, d["gamma"].distribution.pdf(grid) * unit, color=COLORS[geo], lw=2, label="Gamma")
        ax.plot(grid, d["lognormal"].distribution.pdf(grid) * unit, color=LOGNORMAL, lw=1.6, ls="--", label="Lognormal")
        ax.set_title(geo, fontsize=10)
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, 100_000, 200_000, 300_000, 400_000], ["0", "100k", "200k", "300k", "400k"])
        ax.set_xlabel("Household income per year ($)", fontsize=9)
    axes[0].set_ylabel("Share of households per $10,000", fontsize=9)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "income-fits")


def draw_share_by_rent(data: dict[str, dict]) -> None:
    """Draw the share of households that can afford each monthly rent."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    style(ax)
    rents = np.linspace(500, 6000, 200)
    for geo in GEOGRAPHIES:
        income = data[geo]["gamma"].distribution
        ax.plot(rents, 1 - income.cdf(rents * 12 / THRESHOLD), color=COLORS[geo], lw=2, label=geo)
    ax.axvline(RENT, color=MUTED, ls=":", lw=1.2)
    ax.text(RENT + 60, 0.03, f"${RENT:,}", fontsize=9, color=MUTED)
    ax.set_xlim(500, 6000)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.xaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.set_xlabel("Monthly rent", fontsize=9)
    ax.set_ylabel("Share of households that can afford it", fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "share-by-rent")


def draw_hud(data: dict[str, dict]) -> None:
    """Draw the share of households at or below each HUD income limit, one panel per band."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, band in zip(axes, [30, 50, 80], strict=True):
        style(ax)
        rows = hud[hud.ami_share == band].sort_values("persons")
        for geo in GEOGRAPHIES:
            share = data[geo]["gamma"].distribution.cdf(rows.limit.to_numpy())
            ax.plot(rows.persons, share, color=COLORS[geo], lw=2, marker="o", ms=3.5, label=geo)
        ax.set_title(f"{band}% of area median income", fontsize=10)
        ax.set_xlabel("Household size (persons)", fontsize=9)
        ax.set_ylim(0, 1)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_ylabel("Share of households at or below the limit", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "hud-limits")


def draw_rent_by_share(data: dict[str, dict]) -> None:
    """Draw the highest affordable rent for each share of households."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    style(ax)
    shares = np.linspace(0.05, 0.95, 91)
    for geo in GEOGRAPHIES:
        income = data[geo]["gamma"].distribution
        rents = [float(income.quantile(1 - s)) * THRESHOLD / 12 for s in shares]
        ax.plot(shares, rents, color=COLORS[geo], lw=2, label=geo)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.set_xlabel("Share of households that can afford the rent", fontsize=9)
    ax.set_ylabel("Highest affordable monthly rent", fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "rent-by-share")


def draw_rent_fits(data: dict[str, dict]) -> None:
    """Draw the Census gross-rent counts with the better fitted curve, one panel per geography."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    xmax, unit = 5000.0, 1000.0
    grid = np.linspace(1.0, xmax, 400)
    for ax, geo in zip(axes, GEOGRAPHIES, strict=True):
        style(ax)
        d = data[geo]
        edges = np.array(d["rent_edges"])
        counts = np.array(d["rent_counts"])
        drawn = np.isfinite(edges[1:]) & (edges[1:] <= xmax)
        density = counts[drawn] / counts.sum() / np.diff(edges)[drawn] * unit
        ax.bar(edges[:-1][drawn], density, width=np.diff(edges)[drawn], align="edge", color=BARS, label="Census counts")
        dist = d["rent"].distribution
        ax.plot(grid, dist.pdf(grid) * unit, color=COLORS[geo], lw=2, label=type(dist).__name__)
        ax.set_title(geo, fontsize=10)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("Monthly gross rent ($)", fontsize=9)
    axes[0].set_ylabel("Share of renter households per $1,000", fontsize=9)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    save(fig, "rent-fits")


def numbers(data: dict[str, dict]) -> None:
    """Print the figures quoted on the page."""
    medians = pd.read_csv(DATA / "medians.csv").set_index("geography")
    for geo in GEOGRAPHIES:
        d = data[geo]
        g, ln, rent = d["gamma"], d["lognormal"], d["rent"]
        income = g.distribution
        print(f"== {geo}")
        print(f"households {sum(d['income_counts']):,.0f}")
        if geo in medians.index:
            print(f"census median income {medians.income_median[geo]:,.0f}")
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
        rd = rent.distribution
        with config_context(rng=0, sample_size=200_000):
            match = P(income / rd > 12 / THRESHOLD)
        print(f"rent fit {type(rd).__name__} ks {rent.ks:.3f}; pairing affordable {match:.1%}")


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
