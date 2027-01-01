"""Draw the logo, banner and README infographic into docs/assets/.

Run from the repository root with `just brand`. Needs matplotlib and scipy,
which the dev dependency group installs. Text is set in Computer Modern
(matplotlib's mathtext) and saved as outlines, so the SVG logo renders the same
everywhere.
"""

import re
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from scipy import stats

plt.rcParams.update(
    {
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.serif": ["CMU Serif", "cmr10", "DejaVu Serif"],
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "svg.hashsalt": "distribution-algebra",
    }
)

INK = "#1d2433"
PAPER = "#fbfaf6"
# Secondary text: 5.9:1 on PAPER (WCAG AA for body text).
MUTED = "#5b6170"
HAIRLINE = "#e4e1d8"

# One color per distribution family, drawn from the Okabe-Ito colorblind-safe
# palette and darkened where needed so every curve has at least 3:1 contrast
# on white (WCAG 1.4.11). Families that share a row stay distinguishable under
# protan, deutan and tritan simulation, and every key also carries a text label,
# so color is never the only cue.
NORMAL = "#009e73"  # Bluish green.
LOGNORMAL = "#d55e00"  # Vermillion.
BINOMIAL = "#0072b2"  # Blue.
BETA = "#b07a00"  # Dark yellow.
POISSON = "#b04e8d"  # Reddish purple.
GAMMA = "#2c7fb8"  # Sky blue, darkened.
EXPON = "#007a7a"  # Teal.
INVGAMMA = "#3f7f2f"  # Leaf green.
CHI2 = "#b2182b"  # Crimson: vermillion shifted toward red and darkened.
UNIFORM = "#857f00"  # Yellow, darkened to olive.
CAUCHY = "#6a3d9a"  # Purple.
LAPLACE = "#a3323d"  # Crimson.
STUDENT = "#4a7a96"  # Steel blue-gray.
NEGBIN = "#8c564b"  # Brown: orange darkened toward red.
CATEGORICAL = "#3a4a8a"  # Indigo.
MIXTURE = "#c2185b"  # Deep pink.
WEIBULL = "#7b3f00"  # Dark brown.
PARETO = "#9d4edd"  # Violet.
SAMPLES = "#4b5563"  # Slate: no family, just a sample or a grid.

# Operator and function keys carry white glyphs, so each has at least 5:1
# contrast with white. The glyph itself, not the color, says which operator.
OP_ADD = "#b8430b"
OP_SUB = "#8a5a00"
OP_MUL = "#6b3fa0"
OP_DIV = "#005a8c"
FN_CONSTANT = OP_SUB
FN_SAME = OP_MUL
FN_QUERY = INK
FN_FUNCTION = OP_DIV


def rounded(ax, x, y, w, h, r, **kw):
    """Add a rounded rectangle with lower-left corner (x, y) and corner radius `r`; return the patch."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **kw)
    ax.add_patch(p)
    return p


def bell(ax, x0, x1, y0, h, color, mu=0.0, sd=1.0, fill=0.22, lw=3.0, span=3.2, z=3):
    """Draw a filled Gaussian bell between x0 and x1, standing on y0 and `h` tall at its peak.

    `mu` and `sd` place and widen the bell inside the window [-span, span], in
    standard-Normal units. `fill` is the opacity of the area under the curve.
    """
    t = np.linspace(-span, span, 300)
    y = np.exp(-0.5 * ((t - mu) / sd) ** 2)
    xs = x0 + (t + span) / (2 * span) * (x1 - x0)
    ys = y0 + y * h
    ax.fill_between(xs, y0, ys, color=color, alpha=fill, lw=0, zorder=z)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=z + 1)


def curve(ax, x0, x1, y0, h, color, f, lo, hi, fill=0.22, lw=3.0, z=3, ref=None):
    """Draw a filled density `f` over [lo, hi], fitted into the box from x0 to x1, standing on y0.

    The curve is scaled so that height `h` means `ref`. Leave `ref` as None to
    scale this curve's own peak to `h`; pass a shared value so that several
    curves are drawn to the same vertical scale.
    """
    t = np.linspace(lo, hi, 400)
    y = f(t)
    y = y / (ref or np.nanmax(y))
    xs = x0 + (t - lo) / (hi - lo) * (x1 - x0)
    ys = y0 + y * h
    ax.fill_between(xs, y0, ys, color=color, alpha=fill, lw=0, zorder=z)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=z + 1)


def bars(ax, x0, x1, y0, h, color, pmf, ks, fill=1.0, gap=0.28, z=3, ref=None):
    """Draw a probability mass function as rounded bars, one per value in `ks`.

    Bars are scaled like `curve`: height `h` means `ref`, or the tallest bar when
    `ref` is None. Bars below 3% of that height are left out, so tails don't
    clutter the key with slivers.
    """
    p = np.asarray(pmf(ks), dtype=float)
    p = p / (ref or p.max())
    n = len(ks)
    w = (x1 - x0) / n
    # Center the bars that are drawn, whatever part of `ks` they cover.
    shown = np.flatnonzero(p >= 0.03)
    start = (x0 + x1) / 2 - (shown[0] + shown[-1] + 1) / 2 * w
    for i in shown:
        v = p[i]
        ax.add_patch(
            FancyBboxPatch(
                (start + i * w + w * gap / 2, y0),
                w * (1 - gap),
                v * h,
                boxstyle=f"round,pad=0,rounding_size={min(w * (1 - gap) / 2, v * h / 2) * 0.6}",
                fc=color,
                ec="none",
                alpha=fill,
                zorder=z,
            )
        )


def hist(ax, x0, x1, y0, h, color, samples, nbins=28, fill=1.0, z=3):
    """Draw a histogram of `samples` as `nbins` bars between x0 and x1, the tallest `h` high."""
    counts, _ = np.histogram(samples, bins=nbins)
    counts = counts / counts.max()
    w = (x1 - x0) / nbins
    for i, v in enumerate(counts):
        ax.add_patch(
            plt.Rectangle(
                (x0 + i * w, y0), w * 0.82, v * h, fc=color, ec="none", alpha=fill, zorder=z
            )
        )


def save(fig, path, **kw):
    """Save without a timestamp, so re-running the script gives identical SVGs."""
    if path.suffix == ".svg":
        kw["metadata"] = {"Date": None}
    fig.savefig(path, **kw)
    plt.close(fig)


def label(ax, x, y, text, color, size, weight=0.8, **kw):
    """Write `text` at (x, y) with a thin outline in its own color.

    The outline thickens Computer Modern's hairline strokes so small labels stay
    legible. `weight` is the outline width in points.
    """
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    return ax.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        path_effects=[patheffects.withStroke(linewidth=weight, foreground=color)],
        **kw,
    )


def glyph(ax, cx, cy, kind, r, color, lw, z=3):
    """Draw an operator as solid strokes (bolder than any font's glyph)."""
    style = dict(color=color, lw=lw, solid_capstyle="round", zorder=z)
    if kind in ("+", "-", "/"):
        ax.plot([cx - r, cx + r], [cy, cy], **style)
    if kind == "+":
        ax.plot([cx, cx], [cy - r, cy + r], **style)
    if kind == "*":
        d = r * 0.75
        ax.plot([cx - d, cx + d], [cy - d, cy + d], **style)
        ax.plot([cx - d, cx + d], [cy + d, cy - d], **style)
    if kind == "/":
        for dy in (-0.62 * r, 0.62 * r):
            ax.add_patch(plt.Circle((cx, cy + dy), r * 0.24, fc=color, ec="none", zorder=z))
    if kind == "=":
        for dy in (-0.3 * r, 0.3 * r):
            ax.plot([cx - r, cx + r], [cy + dy, cy + dy], **style)


GLYPH_KIND = {r"$+$": "+", r"$-$": "-", r"$\times$": "*", r"$\div$": "/"}


def canvas(w, h, bg=PAPER):
    """Return a figure and borderless axes of `w` x `h` inches on a `bg` background.

    The axes use pixel coordinates (100 per inch) with equal aspect, so every
    other function here can place shapes in pixels.
    """
    fig = plt.figure(figsize=(w, h), dpi=100)
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 100)
    ax.set_ylim(0, h * 100)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(bg)
    return fig, ax


# The logo's keys sit on the dark calculator body, so they use light tints with
# ink glyphs instead: at least 6:1 against the body and against their glyphs.
LOGO_KEYS = [
    (r"$+$", "#f28c4e"),
    (r"$-$", "#e9b44c"),
    (r"$\times$", "#b9a2ef"),
    (r"$\div$", "#6fbbef"),
]
LOGO_SCREEN = "#eef3ea"
LOGO_CURVE = "#007a5a"  # NORMAL, darkened to 4.7:1 on the screen.


def logo_c(ax, ox=0, oy=0, s=1.0):
    """Tiny calculator: screen with a bell curve and four operator keys."""
    # A light rim keeps the dark body visible on dark backgrounds too.
    rounded(
        ax,
        ox + 60 * s,
        oy + 20 * s,
        280 * s,
        360 * s,
        44 * s,
        fc=INK,
        ec="#aab1bf",  # 3:1+ on GitHub's dark background, quiet on light ones.
        lw=2 * s,
        zorder=1,
    )
    rounded(
        ax, ox + 88 * s, oy + 222 * s, 224 * s, 130 * s, 22 * s, fc=LOGO_SCREEN, ec="none", zorder=2
    )
    bell(
        ax,
        ox + 104 * s,
        ox + 296 * s,
        oy + 240 * s,
        92 * s,
        LOGO_CURVE,
        sd=0.9,
        fill=0.25,
        lw=6 * s,
    )
    for i, (g, c) in enumerate(LOGO_KEYS):
        col, row = i % 2, i // 2
        x = ox + 88 * s + col * 120 * s
        y = oy + 124 * s - row * 92 * s
        rounded(ax, x, y, 104 * s, 76 * s, 18 * s, fc=c, ec="none", zorder=2)
        glyph(ax, x + 52 * s, y + 38 * s, GLYPH_KIND[g], 17 * s, INK, 5.5 * s)


def logo(path: Path) -> None:
    """Draw the calculator logo on a transparent background and save it to `path`."""
    fig, ax = canvas(4, 4, bg="none")
    logo_c(ax)
    save(fig, path, dpi=128 if path.suffix == ".png" else 100, transparent=True)


BANNER_W, BANNER_H = 1600, 420


def banner_content(ax, ox=0, oy=0):
    """Draw the banner (logo, name, tagline and an example rule) in a box whose lower left is (ox, oy)."""
    logo_c(ax, ox + 70, oy + 40, 0.85)
    label(ax, ox + 460, oy + 250, "distribution-algebra", INK, 60, 1.2, va="baseline", ha="left")
    label(
        ax,
        ox + 464,
        oy + 178,
        "a calculator for random variables",
        MUTED,
        28,
        0.8,
        va="baseline",
        ha="left",
    )
    ax.plot([ox + 464, ox + 1530], [oy + 140, oy + 140], color=HAIRLINE, lw=1.4)
    eq = r"$X \sim \mathcal{N}(\mu_1, \sigma_1^2),\ \ Y \sim \mathcal{N}(\mu_2, \sigma_2^2)\ \ \Longrightarrow\ \ X + Y \sim \mathcal{N}(\mu_1 + \mu_2,\ \sigma_1^2 + \sigma_2^2)$"
    label(ax, ox + 464, oy + 86, eq, INK, 21, 0.5, va="baseline", ha="left")


def banner(path: Path) -> None:
    """Draw the README banner (logo, name, tagline and an example rule) and save it to `path`."""
    fig, ax = canvas(BANNER_W / 100, BANNER_H / 100)
    banner_content(ax)
    save(fig, path, dpi=200, facecolor=PAPER)


rng = np.random.default_rng(3)
KEY_W, KEY_H = 250, 150
OP_R = 30


def key(ax, x, y, color, draw, text, w=KEY_W):
    """Draw one calculator key: a raised white tile with a plot on it and a caption below.

    `draw` is a plotting function such as the ones `normal` or `pois` return,
    and `color` is passed to it. The key is `w` wide.
    """
    rounded(ax, x, y - 8, w, KEY_H, 26, fc=HAIRLINE, ec="none", zorder=1)
    rounded(ax, x, y, w, KEY_H, 26, fc="white", ec=HAIRLINE, lw=1.2, zorder=2)
    draw(ax, x + 22, x + w - 22, y + 46, KEY_H - 66, color)
    label(ax, x + w / 2, y + 24, text, INK, 20, 0.8, zorder=6)


# Space between neighboring keys, the height of a row, of a group heading, and of
# each line of text under a heading.
GAP, PITCH, HEAD, LINE = 116, 224, 100, 38
# The width of a row of three keys and the two spaces between them.
ROW_W = 3 * KEY_W + 2 * GAP
# Narrower keys for rows that also carry coefficients or exponents.
LIN_KEY_W, POW_KEY_W = 200, 218
# Extra height under a row whose note is written below it, so it clears the next row.
NOTE_ROOM = 26


def power_product(ax, x, ky, cy, first, second, result, note=None):
    """Draw `c * [first]^a * [second]^b = [result]` as one row of narrower keys.

    Each key is `(color, draw, label)`. The exponents are written outside the keys,
    at their top right corners. A `note`, such as the conditions on `c`, `a` and
    `b`, is written below the row.
    """
    w = POW_KEY_W
    label(ax, x + 24, cy, r"$c\,\times$", INK, 22, 0.8)
    x += 52
    key(ax, x, ky, *first, w=w)
    x += w
    label(ax, x + 12, ky + KEY_H - 12, r"$a$", INK, 22, 0.8)
    x += 22
    op(ax, x + 50, cy, r"$\times$", OP_MUL)
    x += 100
    key(ax, x, ky, *second, w=w)
    x += w
    label(ax, x + 12, ky + KEY_H - 12, r"$b$", INK, 22, 0.8)
    x += 22
    glyph(ax, x + 50, cy, "=", 16, INK, 3.6)
    x += 100
    key(ax, x, ky, *result, w=w)
    if note:
        label(ax, x - w / 2 - 150, ky - 30, note, INK, 20, 0.8)


def linear_combination(ax, x, ky, cy, first, second, result, note=None):
    """Draw `a * [first] + b * [second] + c = [result]` as one row of narrower keys.

    The coefficients are plain text outside the keys. Each key is `(color, draw, label)`.
    A `note`, such as the condition `a, b, c in Z`, is written under the `+ c =`.
    """
    w = LIN_KEY_W
    label(ax, x + 24, cy, r"$a\,\times$", INK, 22, 0.8)
    x += 52
    key(ax, x, ky, *first, w=w)
    x += w
    op(ax, x + 40, cy, r"$+$", OP_ADD)
    x += 80
    label(ax, x + 24, cy, r"$b\,\times$", INK, 22, 0.8)
    x += 52
    key(ax, x, ky, *second, w=w)
    x += w
    label(ax, x + 48, cy, r"$+\,c$", INK, 22, 0.8)
    if note:
        label(ax, x + 78, cy - 44, note, INK, 20, 0.8)
    x += 100
    glyph(ax, x + 22, cy, "=", 16, INK, 3.6)
    x += 66
    key(ax, x, ky, *result, w=w)


def with_constant(ax, x, ky, cy, before, operand, after, result, note=None):
    """Draw a rule for one variable and constants, such as `a * [operand] + b = [result]`.

    `before` is written left of the operand key and `after` right of it. A `before`
    of `("base", text)` is written low, so that the key reads as its exponent, and
    an `after` of `("power", text)` is written high, as the key's exponent. A
    `note`, such as the condition `c > 0`, is written below the `before` text.
    """
    kx = x + KEY_W + GAP
    key(ax, kx, ky, *operand)
    if isinstance(before, tuple):
        label(ax, kx - 14, ky + 36, before[1], INK, 34, 0.8, ha="right")
        note_y = ky - 6
    else:
        if before:
            label(ax, kx - 16, cy, before, INK, 26, 0.8, ha="right")
        note_y = cy - 46
    if note:
        label(ax, kx - 16, note_y, note, INK, 20, 0.8, ha="right")
    if isinstance(after, tuple):
        label(ax, kx + KEY_W + 14, ky + KEY_H - 12, after[1], INK, 26, 0.8)
    elif after:
        label(ax, kx + KEY_W + 34, cy, after, INK, 26, 0.8)
    glyph(ax, kx + KEY_W + GAP * 0.77, cy, "=", 16, INK, 3.6)
    key(ax, x + 2 * (KEY_W + GAP), ky, *result)


def op(ax, x, y, symbol, color):
    """Draw an operator button: a colored disc with a white `symbol` glyph.

    A named operator such as `min`, which has no glyph, is a pill with its name.
    """
    if symbol not in GLYPH_KIND:
        rounded(ax, x - 37, y - 24, 74, 48, 24, fc=color, ec="none", zorder=2)
        label(ax, x, y - 1, symbol, "white", 20, 1.0, zorder=3)
        return
    ax.add_patch(plt.Circle((x, y), OP_R, fc=color, ec="none", zorder=2))
    glyph(ax, x, y, GLYPH_KIND[symbol], 13, "white", 3.6)


def normal(mu=0, sd=1, ref=None, lo=-4, hi=4):
    """Return a key-drawing function for a Normal density over [lo, hi]."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.norm.pdf(t, mu, sd), lo, hi, ref=ref
    )


def lognorm(s=0.5, ref=None):
    """Return a key-drawing function for a Lognormal density with shape `s`."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.lognorm.pdf(t, s), 0.001, 3.5, ref=ref
    )


def pois(lam, ref=None):
    """Return a key-drawing function for a Poisson mass function with rate `lam`."""
    return lambda ax, a, b, y, h, c: bars(
        ax, a, b, y, h, c, lambda k: stats.poisson.pmf(k, lam), np.arange(0, 12), ref=ref
    )


def binom(n, p, ref=None):
    """Return a key-drawing function for a Binomial mass function."""
    return lambda ax, a, b, y, h, c: bars(
        ax, a, b, y, h, c, lambda k: stats.binom.pmf(k, n, p), np.arange(0, 13), ref=ref
    )


def poisson_binomial(probabilities, ref=None):
    """Return a key-drawing function for a Poisson-binomial mass function."""
    from distribution_algebra import PoissonBinomial

    dist = PoissonBinomial(probabilities)
    return lambda ax, a, b, y, h, c: bars(
        ax, a, b, y, h, c, dist.pdf, np.arange(0, 13), ref=ref
    )


def count_extremum(kind):
    """Return a key-drawing function for the minimum or maximum of a PoisBin and a Bin."""
    from distribution_algebra import Binomial, PoissonBinomial, maximum, minimum

    pick = minimum if kind == "minimum" else maximum
    dist = pick(PoissonBinomial([0.3, 0.6, 0.6]), Binomial(n=2, p=0.5))
    return lambda ax, a, b, y, h, c: bars(
        ax, a, b, y, h, c, dist.pdf, np.arange(0, 13), ref=0.7
    )


def random_sum_of_coin_flips_and_faces():
    """Return a key-drawing function for the sum of a Binomial number of 1-or-2 faces."""
    from distribution_algebra import Binomial, Categorical, random_sum

    dist = random_sum(count=Binomial(n=3, p=0.5), summand=Categorical({1: 0.5, 2: 0.5}))
    return lambda ax, a, b, y, h, c: bars(
        ax, a, b, y, h, c, dist.pdf, np.arange(0, 13), ref=0.35
    )


def _one_or_two(k):
    """Return the mass function of a fair two-sided die with faces 1 and 2."""
    return ((k >= 1) & (k <= 2)) / 2


def hypergeometric(population, successes, draws):
    """Return a key-drawing function for a Hypergeometric mass function."""
    return lambda ax, a, b, y, h, c: bars(
        ax, a, b, y, h, c, lambda k: stats.hypergeom.pmf(k, population, successes, draws),
        np.arange(0, draws + 1),
    )


def nbinom(r, p, ref=None):
    """Return a key-drawing function for a Negative Binomial mass function."""
    return lambda ax, a, b, y, h, c: bars(
        ax, a, b, y, h, c, lambda k: stats.nbinom.pmf(k, r, p), np.arange(0, 13), ref=ref
    )


def dice(pmf, ref):
    """Return a key-drawing function for a Categorical with the given `pmf` on 0..12."""
    return lambda ax, a, b, y, h, c: bars(ax, a, b, y, h, c, pmf, np.arange(0, 13), ref=ref)


def _die(k):
    """Return the mass function of one fair six-sided die."""
    return ((k >= 1) & (k <= 6)) / 6


def _two_dice(k):
    """Return the mass function of the sum of two fair dice."""
    return np.clip(6 - np.abs(k - 7), 0, None) * ((k >= 2) & (k <= 12)) / 36


def _two_dice_product(k):
    """Return the mass function of the product of two fair dice, in steps of three.

    The products run up to 36, so they are pooled by threes to fit the key.
    """
    faces = np.arange(1, 7)
    products = np.outer(faces, faces).ravel()
    return np.array([np.mean(np.ceil(products / 3) == i) for i in k])


def _die_given_sum_at_least_eight(k):
    """Return the mass function of one fair die X, given that X plus a second die is at least 8."""
    return (k - 1) * ((k >= 2) & (k <= 6)) / 15


def _higher_die(k):
    """Return the mass function of the larger of two fair dice."""
    return (2 * k - 1) * ((k >= 1) & (k <= 6)) / 36


def _lower_die(k):
    """Return the mass function of the smaller of two fair dice."""
    return (13 - 2 * k) * ((k >= 1) & (k <= 6)) / 36


def beta(a_, b_):
    """Return a key-drawing function for a Beta(`a_`, `b_`) density."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.beta.pdf(t, a_, b_), 0.01, 0.99
    )


def gamma(k, theta, ref=None):
    """Return a key-drawing function for a Gamma density with shape `k` and scale `theta`."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.gamma.pdf(t, k, scale=theta), 0.001, 9, ref=ref
    )


def inverse_gamma(shape, scale, ref=None):
    """Return a key-drawing function for an inverse gamma density over [0, 4]."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.invgamma.pdf(t, shape, scale=scale), 0.001, 4, ref=ref
    )


def expon(theta, ref=None):
    """Return a key-drawing function for an Exponential density with scale `theta`."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.expon.pdf(t, scale=theta), 0.0, 6, ref=ref
    )


def weibull(k, scale, ref=None):
    """Return a key-drawing function for a Weibull density with shape `k` over [0, 4]."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.weibull_min.pdf(t, k, scale=scale), 0.001, 4, ref=ref
    )


def pareto(shape, scale=1.0, ref=None):
    """Return a key-drawing function for a Pareto density over [0, 5]."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.pareto.pdf(t, shape, scale=scale), 0.0, 5, ref=ref
    )


def chi2(k, ref=None, hi=12, cap=None):
    """Return a key-drawing function for a Chi-squared density on [0, hi].

    Below 2 degrees of freedom the density is infinite at 0, so `cap` clips it at
    that height (in the same units as the density).
    """
    return lambda ax, a, b, y, h, c: curve(
        ax,
        a,
        b,
        y,
        h,
        c,
        lambda t: np.minimum(stats.chi2.pdf(t, k), cap or np.inf),
        0.0,
        hi,
        ref=ref,
    )


def cauchy(loc=0.0, scale=1.0, ref=None):
    """Return a key-drawing function for a Cauchy density over [-4.5, 4.5]."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.cauchy.pdf(t, loc, scale), -4.5, 4.5, ref=ref
    )


def studentt(df, loc=0.0, scale=1.0, ref=None):
    """Return a key-drawing function for a Student's t density over [-4.5, 4.5]."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.t.pdf(t, df, loc, scale), -4.5, 4.5, ref=ref
    )


def laplace(loc=0.0, scale=1.0, ref=None):
    """Return a key-drawing function for a Laplace density over [-4.5, 4.5]."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.laplace.pdf(t, loc, scale), -4.5, 4.5, ref=ref
    )


def root_gamma(k, theta=1.0, ref=None):
    """Return a key-drawing function for the density of the square root of a Gamma(`k`, `theta`)."""
    return lambda ax, a, b, y, h, c: curve(
        ax,
        a,
        b,
        y,
        h,
        c,
        lambda t: 2 * t * stats.gamma.pdf(t * t, k, scale=theta),
        0.0,
        3.2,
        ref=ref,
    )


def uniform(lo_, hi_, ref=None):
    """Return a key-drawing function for a Uniform density on [`lo_`, `hi_`]."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.uniform.pdf(t, lo_, hi_ - lo_), -0.5, 6.5, ref=ref
    )


def irwinhall(n, low, width, ref=None):
    """Return a key-drawing function for a sum of `n` Uniforms of `width`, from `low`, over [-0.5, 6.5]."""
    return lambda ax, a, b, y, h, c: curve(
        ax,
        a,
        b,
        y,
        h,
        c,
        lambda t: stats.irwinhall.pdf(t, n, loc=low, scale=width),
        -0.5,
        6.5,
        ref=ref,
    )


def samples(ax, a, b, y, h, c):
    """Draw a histogram of a Monte Carlo sample, standing for a sampled result.

    The sample is Beta(2, 5) times Poisson(4), a combination with no closed form.
    """
    s = stats.beta.rvs(2, 5, size=40000, random_state=rng) * stats.poisson.rvs(
        4, size=40000, random_state=rng
    )
    hist(ax, a, b, y, h, c, s[s < 3.2], nbins=26)


def poisson_sum_of_lognormals(ax, a, b, y, h, c):
    """Draw the density of a Poisson(4) number of Lognormal terms, a sum computed on a grid."""
    from distribution_algebra import Lognormal, Poisson, random_sum

    total = random_sum(count=Poisson(lam=4), summand=Lognormal(mean=1.0, var=0.6))
    curve(ax, a, b, y, h, c, total.pdf, 0, 11)


def gamma_plus_lognormal(ax, a, b, y, h, c):
    """Draw the density of Gamma(2, 1) plus Lognormal(0, 0.36), a sum computed on a grid."""
    step = 0.01
    t = (np.arange(900) + 0.5) * step
    density = np.convolve(stats.gamma.pdf(t, 2), stats.lognorm.pdf(t, 0.6))[: len(t)] * step
    curve(ax, a, b, y, h, c, lambda x: np.interp(x, t, density), 0, 9)


NREF = stats.norm.pdf(0, 0, 0.8)
PREF = stats.poisson.pmf(1, 2)
BREF = stats.binom.pmf(2, 5, 0.5)
NBREF = stats.nbinom.pmf(1, 2, 0.5)
GREF = stats.gamma.pdf(0.8, 2, scale=0.8)
UREF = stats.uniform.pdf(0.5, 0, 2)
IREF = stats.uniform.pdf(0.5, 0, 1)
CREF = stats.cauchy.pdf(0, 0, 0.6)
TREF_T = stats.t.pdf(0, 3, 0, 0.8)
LREF = stats.lognorm.pdf(np.linspace(0.01, 3, 2000), 0.4).max()


def point(ax, a, b, y, h, c):
    """A point mass: one bar in the middle of an empty axis."""
    mid = (a + b) / 2
    rounded(ax, mid - 7, y, 14, h, 5, fc=c, ec="none", zorder=3)
    ax.plot([a, b], [y, y], color=c, lw=1.2, alpha=0.4, zorder=3)


def scaled_lognorm(s_, scale):
    """Return a key-drawing function for a Lognormal with shape `s_` and the given `scale`.

    All such keys share one vertical scale (that of scale 0.7), so scaling by a
    constant visibly stretches the curve.
    """
    ref = stats.lognorm.pdf(np.linspace(0.01, 4, 2000), s_, scale=0.7).max()
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.lognorm.pdf(t, s_, scale=scale), 0.001, 4, ref=ref
    )


def fn_key(ax, cx, cy, text, color, w=124, note=None):
    """A calculator function key (such as `cX` or `1 - X`), shown as a pill.

    The pill is `w` wide and centered on `cx`, or wider if `text` needs the
    room, in which case it grows to the left so it keeps clear of the next key.
    A `note`, such as the condition `c > 0`, is written below the pill, outside it.
    """
    need = TextPath((0, 0), text, size=22 * 100 / 72).get_extents().width + 44
    if need > w:
        cx -= (need - w) / 2
        w = need
    rounded(ax, cx - w / 2, cy - 28, w, 56, 28, fc=color, ec="none", zorder=2)
    label(ax, cx, cy - 1, text, "white", 22, 1.0, zorder=3)
    if note:
        label(ax, cx, cy - 58, note, INK, 20, 0.8)


def _n(mu, sd):
    """Return a Normal key-drawing function on the shared scale of the infographic."""
    return normal(mu, sd, NREF, -4.5, 4.5)


LABEL = {
    "N": r"$\mathcal{N}$",
    "L": r"$\mathrm{LogN}$",
    "P": r"$\mathrm{Pois}$",
    "B": r"$\mathrm{Bin}$",
    "G": r"$\mathrm{Beta}$",
    "Ga": r"$\mathrm{Gamma}$",
    "E": r"$\mathrm{Exp}$",
    "W": r"$\mathrm{Weibull}$",
    "Pa": r"$\mathrm{Pareto}$",
    "C": r"$\chi^2$",
    "U": r"$\mathrm{Unif}$",
    "IH": r"$\mathrm{IrwinHall}$",
    "Ca": r"$\mathrm{Cauchy}$",
    "La": r"$\mathrm{Laplace}$",
    "T": r"$\mathrm{t}$",
    "NB": r"$\mathrm{NegBin}$",
    "Cat": r"$\mathrm{Cat}$",
    "Mix": r"$\mathrm{Mix}$",
}

# Rows are ("op", left key, operator, operator color, right key, result key) for
# two distributions, or ("fn", function key, key, result key) for one. Each key
# is (color, drawing function, label). Shapes in a row share one scale.
SUMS = [
    # Any linear combination of independent Normals is Normal.
    (
        "lin",
        (NORMAL, _n(-1.2, 0.8), LABEL["N"]),
        (NORMAL, _n(1.6, 0.9), LABEL["N"]),
        (NORMAL, _n(0.4, 1.2), LABEL["N"]),
    ),
    (
        "lin",
        (CAUCHY, cauchy(-1.2, 0.6, CREF), LABEL["Ca"]),
        (CAUCHY, cauchy(1.6, 0.8, CREF), LABEL["Ca"]),
        (CAUCHY, cauchy(0.4, 1.4, CREF), LABEL["Ca"]),
    ),
    (
        "lin",
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        (CATEGORICAL, dice(_two_dice, 11 / 36), LABEL["Cat"]),
        r"$a,b,c\in\mathbb{Z}$",
    ),
    (
        "op",
        (POISSON, pois(2, PREF), LABEL["P"]),
        r"$+$",
        OP_ADD,
        (POISSON, pois(3, PREF), LABEL["P"]),
        (POISSON, pois(5, PREF), LABEL["P"]),
    ),
    (
        "op",
        (BINOMIAL, binom(5, 0.5, BREF), r"$\mathrm{Bin}(m,p)$"),
        r"$+$",
        OP_ADD,
        (BINOMIAL, binom(7, 0.5, BREF), r"$\mathrm{Bin}(n,p)$"),
        (BINOMIAL, binom(12, 0.5, BREF), r"$\mathrm{Bin}(m\!+\!n,p)$"),
    ),
    (
        "op",
        (BINOMIAL, binom(1, 0.3, 0.7), r"$\mathrm{Bin}(m,p)$"),
        r"$+$",
        OP_ADD,
        (BINOMIAL, binom(2, 0.6, 0.7), r"$\mathrm{Bin}(n,q)$"),
        (BINOMIAL, poisson_binomial([0.3, 0.6, 0.6], 0.7), r"$\mathrm{PoisBin}\ (p\neq q)$"),
    ),
    (
        "op",
        (BINOMIAL, poisson_binomial([0.2, 0.5], 0.7), r"$\mathrm{PoisBin}$"),
        r"$+$",
        OP_ADD,
        (BINOMIAL, poisson_binomial([0.4, 0.7, 0.8], 0.7), r"$\mathrm{PoisBin}$"),
        (BINOMIAL, poisson_binomial([0.2, 0.5, 0.4, 0.7, 0.8], 0.7), r"$\mathrm{PoisBin}$"),
    ),
    (
        "op",
        (GAMMA, gamma(2, 0.8, GREF), r"$\mathrm{Gamma}(k_1,\theta)$"),
        r"$+$",
        OP_ADD,
        (GAMMA, gamma(3, 0.8, GREF), r"$\mathrm{Gamma}(k_2,\theta)$"),
        (GAMMA, gamma(5, 0.8, GREF), r"$\mathrm{Gamma}(k_1\!+\!k_2,\theta)$"),
    ),
    (
        "op",
        (EXPON, expon(1.0), r"$\mathrm{Exp}(\lambda)$"),
        r"$-$",
        OP_SUB,
        (EXPON, expon(1.0), r"$\mathrm{Exp}(\lambda)$"),
        (LAPLACE, laplace(0, 1.0), r"$\mathrm{Laplace}(0,1/\lambda)$"),
    ),
    (
        "op",
        (NEGBIN, nbinom(2, 0.5, NBREF), r"$\mathrm{NegBin}(r_1,p)$"),
        r"$+$",
        OP_ADD,
        (NEGBIN, nbinom(3, 0.5, NBREF), r"$\mathrm{NegBin}(r_2,p)$"),
        (NEGBIN, nbinom(5, 0.5, NBREF), r"$\mathrm{NegBin}(r_1\!+\!r_2,p)$"),
    ),
    (
        "op",
        (UNIFORM, uniform(0, 1, IREF), r"$\mathrm{Unif}(a,a\!+\!w)$"),
        r"$+$",
        OP_ADD,
        (UNIFORM, uniform(1, 2, IREF), r"$\mathrm{Unif}(b,b\!+\!w)$"),
        (UNIFORM, irwinhall(2, 1, 1, IREF), r"$\mathrm{IH}(2,a\!+\!b,w)$"),
    ),
    (
        "op",
        (UNIFORM, irwinhall(2, 0, 1, IREF), r"$\mathrm{IH}(m,a,w)$"),
        r"$+$",
        OP_ADD,
        (UNIFORM, irwinhall(3, 1, 1, IREF), r"$\mathrm{IH}(n,b,w)$"),
        (UNIFORM, irwinhall(5, 1, 1, IREF), r"$\mathrm{IH}(m\!+\!n,a\!+\!b,w)$"),
    ),
]
PRODUCTS = [
    (
        "pow",
        (LOGNORMAL, lognorm(0.5, LREF), LABEL["L"]),
        (LOGNORMAL, lognorm(0.4, LREF), LABEL["L"]),
        (LOGNORMAL, lognorm(0.64, LREF), LABEL["L"]),
        r"$c > 0,\ \ a, b \neq 0,\ \ \mathrm{the\ second\ LogN\ is\ optional}$",
    ),
    (
        "op",
        (NORMAL, normal(), r"$\mathcal{N}(0,\sigma^2)$"),
        r"$\div$",
        OP_DIV,
        (NORMAL, normal(), r"$\mathcal{N}(0,\sigma^2)$"),
        (CAUCHY, cauchy(), LABEL["Ca"]),
    ),
    (
        "op",
        (NORMAL, normal(), r"$\mathcal{N}(0,s^2)$"),
        r"$\div$",
        OP_DIV,
        (GAMMA, root_gamma(1.5, 1.0), r"$\sqrt{\mathrm{Gamma}(\frac{k}{2},\theta)}$"),
        (STUDENT, studentt(3, 0, 0.8, TREF_T), r"$\mathrm{t}_k(0,s\sqrt{2/k\theta})$"),
    ),
    (
        "op",
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        r"$\times$",
        OP_MUL,
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        (CATEGORICAL, dice(_two_dice_product, None), LABEL["Cat"]),
    ),
]
def beta_key(a_, b_):
    """Return a key-drawing function for a Beta(`a_`, `b_`) density on one shared scale."""
    return lambda ax, a, b, y, h, c: curve(
        ax, a, b, y, h, c, lambda t: stats.beta.pdf(t, a_, b_), -0.15, 1.15, ref=3.5
    )


def unit(pdf):
    """Return a key-drawing function for a density on [0, 1], with room on either side.

    Every such key shares one vertical scale, so a Uniform and the Betas it
    turns into can be compared.
    """
    return lambda ax, a, b, y, h, c: curve(ax, a, b, y, h, c, pdf, -0.15, 1.15, ref=2.0)


def bernoulli(p):
    """Return a key-drawing function for a Bernoulli mass function, as two bars."""
    return lambda ax, a, b, y, h, c: bars(
        ax, a, b, y, h, c, lambda k: stats.binom.pmf(k, 1, p), np.arange(0, 2), ref=1.0
    )


# The minimum or maximum of two independent variables.
EXTREMA = [
    (
        "op",
        (EXPON, expon(1.0, ref=1.5), LABEL["E"]),
        r"$\min$",
        OP_ADD,
        (EXPON, expon(2.0, ref=1.5), LABEL["E"]),
        (EXPON, expon(2 / 3, ref=1.5), LABEL["E"]),
    ),
    (
        "op",
        (WEIBULL, weibull(2, 1.6, 1.3), r"$\mathrm{Weibull}(k,\lambda_1)$"),
        r"$\min$",
        OP_ADD,
        (WEIBULL, weibull(2, 2.2, 1.3), r"$\mathrm{Weibull}(k,\lambda_2)$"),
        (WEIBULL, weibull(2, 1.3, 1.3), r"$\mathrm{Weibull}(k,\lambda)$"),
        r"$\lambda^{-k}=\lambda_1^{-k}+\lambda_2^{-k}$",
    ),
    (
        "op",
        (PARETO, pareto(1, ref=4), r"$\mathrm{Pareto}(\alpha_1,x_m)$"),
        r"$\min$",
        OP_ADD,
        (PARETO, pareto(2, ref=4), r"$\mathrm{Pareto}(\alpha_2,x_m)$"),
        (PARETO, pareto(3, ref=4), r"$\mathrm{Pareto}(\alpha_1\!+\!\alpha_2,x_m)$"),
    ),
    (
        "op",
        (NEGBIN, nbinom(1, 0.3, 0.64), r"$\mathrm{Geom}(p)$"),
        r"$\min$",
        OP_ADD,
        (NEGBIN, nbinom(1, 0.4, 0.64), r"$\mathrm{Geom}(q)$"),
        (NEGBIN, nbinom(1, 0.58, 0.64), r"$\mathrm{Geom}(p\!+\!q\!-\!pq)$"),
    ),
    (
        "op",
        (BINOMIAL, bernoulli(0.7), r"$\mathrm{Bin}(1,p)$"),
        r"$\min$",
        OP_ADD,
        (BINOMIAL, bernoulli(0.6), r"$\mathrm{Bin}(1,q)$"),
        (BINOMIAL, bernoulli(0.42), r"$\mathrm{Bin}(1,pq)$"),
    ),
    (
        "op",
        (BINOMIAL, bernoulli(0.3), r"$\mathrm{Bin}(1,p)$"),
        r"$\max$",
        OP_SUB,
        (BINOMIAL, bernoulli(0.4), r"$\mathrm{Bin}(1,q)$"),
        (BINOMIAL, bernoulli(0.58), r"$\mathrm{Bin}(1,p\!+\!q\!-\!pq)$"),
    ),
    (
        "op",
        (BETA, beta_key(1, 1.5), r"$\mathrm{Beta}(1,\beta_1)$"),
        r"$\min$",
        OP_ADD,
        (BETA, beta_key(1, 2), r"$\mathrm{Beta}(1,\beta_2)$"),
        (BETA, beta_key(1, 3.5), r"$\mathrm{Beta}(1,\beta_1\!+\!\beta_2)$"),
    ),
    (
        "op",
        (BETA, beta_key(1.5, 1), r"$\mathrm{Beta}(\alpha_1,1)$"),
        r"$\max$",
        OP_SUB,
        (BETA, beta_key(2, 1), r"$\mathrm{Beta}(\alpha_2,1)$"),
        (BETA, beta_key(3.5, 1), r"$\mathrm{Beta}(\alpha_1\!+\!\alpha_2,1)$"),
    ),
    (
        "op",
        (BINOMIAL, poisson_binomial([0.3, 0.6, 0.6], 0.7), r"$\mathrm{PoisBin}$"),
        r"$\min$",
        OP_ADD,
        (BINOMIAL, binom(2, 0.5, 0.7), r"$\mathrm{Bin}(n,p)$"),
        (CATEGORICAL, count_extremum('minimum'), LABEL["Cat"]),
    ),
    (
        "op",
        (BINOMIAL, poisson_binomial([0.3, 0.6, 0.6], 0.7), r"$\mathrm{PoisBin}$"),
        r"$\max$",
        OP_SUB,
        (BINOMIAL, binom(2, 0.5, 0.7), r"$\mathrm{Bin}(n,p)$"),
        (CATEGORICAL, count_extremum('maximum'), LABEL["Cat"]),
    ),
    (
        "op",
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        r"$\min$",
        OP_ADD,
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        (CATEGORICAL, dice(_lower_die, 11 / 36), LABEL["Cat"]),
    ),
    (
        "op",
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        r"$\max$",
        OP_SUB,
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        (CATEGORICAL, dice(_higher_die, 11 / 36), LABEL["Cat"]),
    ),
]
# A "fn" row whose function key is None states that two distributions are the
# same, so that every rule for the right-hand one applies to the left-hand one.
SPECIAL = [
    (
        "fn",
        None,
        (EXPON, expon(1.0), LABEL["E"]),
        (GAMMA, gamma(1, 1.0), r"$\mathrm{Gamma}(1,\theta)$"),
    ),
    (
        "fn",
        None,
        (WEIBULL, weibull(1, 1.0), r"$\mathrm{Weibull}(1,\lambda)$"),
        (GAMMA, gamma(1, 1.0), r"$\mathrm{Gamma}(1,\lambda)$"),
    ),
    (
        "fn",
        None,
        (WEIBULL, weibull(2, 1.4), r"$\mathrm{Rayleigh}(\sigma)$"),
        (WEIBULL, weibull(2, 1.4), r"$\mathrm{Weibull}(2,\sigma\sqrt{2})$"),
    ),
    (
        "fn",
        None,
        (PARETO, pareto(2), r"$\mathrm{Lomax}(\alpha,\lambda)$"),
        (PARETO, pareto(2), r"$\mathrm{Pareto}(\alpha,\lambda)\!-\!\lambda$"),
    ),
    (
        "fn",
        None,
        (CHI2, chi2(3), r"$\chi^2(k)$"),
        (
            GAMMA,
            lambda ax, a, b, y, h, c: curve(
                ax, a, b, y, h, c, lambda t: stats.gamma.pdf(t, 1.5, scale=2.0), 0.0, 12
            ),
            r"$\mathrm{Gamma}(\frac{k}{2},2)$",
        ),
    ),
    (
        "fn",
        None,
        (NEGBIN, nbinom(1, 0.4), r"$\mathrm{Geom}$"),
        (NEGBIN, nbinom(1, 0.4), r"$\mathrm{NegBin}(1,p)$"),
    ),
    (
        "fn",
        None,
        (CATEGORICAL, hypergeometric(20, 8, 6), r"$\mathrm{HypGeom}(N,K,n)$"),
        (CATEGORICAL, hypergeometric(20, 8, 6), LABEL["Cat"]),
    ),
    (
        "fn",
        None,
        (UNIFORM, unit(stats.uniform.pdf), LABEL["U"]),
        (BETA, unit(lambda t: stats.beta.pdf(t, 1, 1)), r"$\mathrm{Beta}(1,1)$"),
    ),
    (
        "fn",
        None,
        (UNIFORM, uniform(0, 1, IREF), r"$\mathrm{Unif}(a,a\!+\!w)$"),
        (UNIFORM, irwinhall(1, 0, 1, IREF), r"$\mathrm{IH}(1,a,w)$"),
    ),
    (
        "fn",
        None,
        (BINOMIAL, binom(5, 0.5, BREF), r"$\mathrm{Bin}(n,p)$"),
        (
            BINOMIAL,
            poisson_binomial([0.5] * 5, BREF),
            r"$\mathrm{PoisBin}(p,\ldots,p)$",
        ),
    ),
    (
        "fn",
        None,
        (STUDENT, studentt(1, 0, 1.0, CREF * 0.6), r"$\mathrm{t}_1(\mu,\sigma)$"),
        (CAUCHY, cauchy(0, 1.0, CREF * 0.6), r"$\mathrm{Cauchy}(\mu,\sigma)$"),
    ),
]
SAME = [
    (
        "fn",
        r"$X\!+\!\cdots\!+\!X$",
        (NORMAL, _n(0, 0.8), r"$X$"),
        (NORMAL, _n(0, 2.0), r"$nX$"),
        FN_SAME,
    ),
    ("fn", r"$X\!-\!X$", (NORMAL, _n(0, 0.8), r"$X$"), (INK, point, r"$0$")),
    (
        "op",
        (GAMMA, gamma(2, 0.8, GREF), r"$X\sim\mathrm{Gamma}(k_1,\theta)$"),
        r"$\div$",
        OP_DIV,
        (GAMMA, gamma(5, 0.8, GREF), r"$X\!+\!\mathrm{Gamma}(k_2,\theta)$"),
        (BETA, beta_key(2, 3), r"$\mathrm{Beta}(k_1,k_2)$"),
    ),
]
CONSTANT = [
    (
        "const",
        ("base", r"$c$"),
        (NORMAL, normal(), LABEL["N"]),
        None,
        (LOGNORMAL, lognorm(0.6), LABEL["L"]),
        r"$c > 0$",
    ),
    (
        "const",
        r"$c\,\times$",
        (GAMMA, gamma(2, 0.8), LABEL["Ga"]),
        None,
        (GAMMA, gamma(2, 1.6, GREF), LABEL["Ga"]),
        r"$c > 0$",
    ),
    (
        "const",
        r"$c\,\div$",
        (GAMMA, gamma(3, 0.5), r"$\mathrm{Gamma}(k,\theta)$"),
        None,
        (INVGAMMA, inverse_gamma(3, 2.0), r"$\mathrm{InvGamma}(k,c/\theta)$"),
        r"$c > 0$",
    ),
    (
        "const",
        r"$c\,\times$",
        (INVGAMMA, inverse_gamma(3, 2.0), r"$\mathrm{InvGamma}(\alpha,\beta)$"),
        None,
        (INVGAMMA, inverse_gamma(3, 4.0), r"$\mathrm{InvGamma}(\alpha,c\beta)$"),
        r"$c > 0$",
    ),
    (
        "const",
        None,
        (NORMAL, normal(), r"$\mathcal{N}(0,\sigma^2)$"),
        ("power", r"$2$"),
        (GAMMA, chi2(1, hi=5, cap=stats.chi2.pdf(0.12, 1)), r"$\mathrm{Gamma}(\frac{1}{2},2\sigma^2)$"),
    ),
    (
        "const",
        r"$a\,\times$",
        (UNIFORM, uniform(0, 2, UREF), LABEL["U"]),
        r"$+\,b$",
        (UNIFORM, uniform(1, 4, UREF), LABEL["U"]),
        r"$a \neq 0$",
    ),
    (
        "const",
        r"$c\,\div$",
        (CAUCHY, cauchy(0, 0.6, CREF), LABEL["Ca"]),
        None,
        (CAUCHY, cauchy(0, 1.6, CREF), LABEL["Ca"]),
    ),
    (
        "const",
        r"$a\,\times$",
        (STUDENT, studentt(3, 0, 0.7, TREF_T), r"$\mathrm{t}_k$"),
        r"$+\,b$",
        (STUDENT, studentt(3, 0.8, 1.2, TREF_T), r"$\mathrm{t}_k$"),
        r"$a \neq 0$",
    ),
    (
        "const",
        r"$a\,\times$",
        (LAPLACE, laplace(0, 0.7, 0.72), LABEL["La"]),
        r"$+\,b$",
        (LAPLACE, laplace(0.8, 1.2, 0.72), LABEL["La"]),
        r"$a \neq 0$",
    ),
    (
        "const",
        r"$c\,\times$",
        (WEIBULL, weibull(2, 1.0, 0.9), r"$\mathrm{Weibull}(k,\lambda)$"),
        None,
        (WEIBULL, weibull(2, 1.8, 0.9), r"$\mathrm{Weibull}(k,c\lambda)$"),
        r"$c > 0$",
    ),
    (
        "const",
        r"$a\,\times$",
        (PARETO, pareto(2, 0.8, 1.8), LABEL["Pa"]),
        r"$+\,b$",
        (PARETO, pareto(2, 1.8, 1.8), LABEL["Pa"]),
        r"$a > 0$",
    ),
    (
        "const",
        None,
        (WEIBULL, weibull(2, 1.4), r"$\mathrm{Weibull}(k,\lambda)$"),
        ("power", r"$p$"),
        (WEIBULL, weibull(1, 1.4), r"$\mathrm{Weibull}(k/p,\lambda^p)$"),
        r"$p > 0$",
    ),
    (
        "const",
        None,
        (GAMMA, gamma(1, 1.0), r"$\mathrm{Gamma}(1,\theta)$"),
        ("power", r"$p$"),
        (WEIBULL, weibull(2, 1.2), r"$\mathrm{Weibull}(1/p,\theta^p)$"),
        r"$p > 0$",
    ),
    (
        "const",
        None,
        (PARETO, pareto(3), r"$\mathrm{Pareto}(\alpha,x_m)$"),
        ("power", r"$p$"),
        (PARETO, pareto(1.5), r"$\mathrm{Pareto}(\alpha/p,x_m^p)$"),
        r"$p > 0$",
    ),
    ("const", r"$1\,-$", (BETA, beta(2, 5), LABEL["G"]), None, (BETA, beta(5, 2), LABEL["G"])),
]
# |N(0, 1)| folds the bell onto x >= 0, doubling its height there. Both keys share
# the folded peak as their scale, so the fold visibly doubles the curve.
HREF = 2 * stats.norm.pdf(0)


def folded_normal(ax, a, b, y, h, c):
    """A standard Normal truncated to x >= 0, on the same window and scale as `normal(ref=HREF)`."""
    curve(
        ax, a, b, y, h, c, lambda t: np.where(t >= 0, 2 * stats.norm.pdf(t), 0.0), -4, 4, ref=HREF
    )


# Functions of one variable: exp of an Exponential is a Pareto, and |X| folds a
# centered Normal onto its truncation to x >= 0. log undoes exp, which the note
# under each heading says instead of a second row.
FUNCTIONS = [
    (
        "fn",
        r"$\exp X$",
        (GAMMA, gamma(1, 1.0), r"$\mathrm{Gamma}(1,\theta)$"),
        (PARETO, pareto(1.5), r"$\mathrm{Pareto}(1/\theta,1)$"),
        FN_FUNCTION,
    ),
    (
        "fn",
        r"$|X|$",
        (NORMAL, normal(ref=HREF), r"$\mathcal{N}(0,\sigma^2)$"),
        (NORMAL, folded_normal, r"$\mathrm{Trunc}\,\mathcal{N}$"),
        FN_FUNCTION,
    ),
    (
        "fn",
        r"$|X|$",
        (
            UNIFORM,
            lambda ax, a, b, y, h, c: curve(
                ax, a, b, y, h, c, lambda t: stats.uniform.pdf(t, -1, 2), -1.3, 1.3, ref=1.0
            ),
            r"$\mathrm{Unif}(-h,h)$",
        ),
        (
            UNIFORM,
            lambda ax, a, b, y, h, c: curve(
                ax, a, b, y, h, c, lambda t: stats.uniform.pdf(t, 0, 1), -0.3, 1.3, ref=1.0
            ),
            r"$\mathrm{Unif}(0,h)$",
        ),
        FN_FUNCTION,
    ),
    (
        "fn",
        (r"$|X|$", r"$X \geq 0$"),
        (MUTED, lambda ax, a, b, y, h, c: generic_x(ax, a, b, y, h, c), r"$X$"),
        (MUTED, lambda ax, a, b, y, h, c: generic_x(ax, a, b, y, h, c), r"$X$"),
        FN_FUNCTION,
    ),
]
# Truncating a standard Normal to [-1, 1.5]: drawn on the scale of the truncated
# peak, so the untruncated curve is visibly lower.
TLO, THI = -1.0, 1.5
TMASS = stats.norm.cdf(THI) - stats.norm.cdf(TLO)
TREF = stats.norm.pdf(0) / TMASS
TAIL_C = 1.0


def truncated_normal(ax, a, b, y, h, c):
    """A standard Normal given that it lies in [TLO, THI], on the scale `TREF`."""
    curve(
        ax,
        a,
        b,
        y,
        h,
        c,
        lambda t: np.where((t >= TLO) & (t <= THI), stats.norm.pdf(t) / TMASS, 0.0),
        -4,
        4,
        ref=TREF,
    )


def normal_tail(ax, a, b, y, h, c):
    """A standard Normal with the tail beyond `TAIL_C` shaded and marked by a dashed line."""
    lo, hi = -4, 4
    curve(ax, a, b, y, h, c, stats.norm.pdf, lo, hi)
    t = np.linspace(TAIL_C, hi, 200)
    xs = a + (t - lo) / (hi - lo) * (b - a)
    ax.fill_between(xs, y, y + stats.norm.pdf(t) / stats.norm.pdf(0) * h, color=c, alpha=0.6, lw=0, zorder=3)
    xc = a + (TAIL_C - lo) / (hi - lo) * (b - a)
    ax.plot([xc, xc], [y, y + h], color=INK, lw=1.6, ls=(0, (3, 3)), zorder=5)


def probability(value):
    """Return a key-drawing function that shows the number `value`, rounded to 2 places."""
    return lambda ax, a, b, y, h, c: label(
        ax, (a + b) / 2, y + h / 2, rf"${value:.2f}$", INK, 40, 1.0, zorder=3
    )


# A distribution that is not tied to any family, for rules that hold for every one:
# a skewed curve in a neutral color.
GENERIC = MUTED
GLO, GHI = 1.5, 5.0
GMASS = stats.gamma.cdf(GHI, 3) - stats.gamma.cdf(GLO, 3)
GREF = stats.gamma.pdf(2.0, 3) / GMASS
GEN_C = 5.0


def generic_x(ax, a, b, y, h, c):
    """A generic skewed distribution."""
    curve(ax, a, b, y, h, c, lambda t: stats.gamma.pdf(t, 3), 0, 9, ref=GREF)


def generic_truncated(ax, a, b, y, h, c):
    """The generic distribution given that it lies in [`GLO`, `GHI`], on the scale of the truncated peak."""
    curve(
        ax,
        a,
        b,
        y,
        h,
        c,
        lambda t: np.where((t >= GLO) & (t <= GHI), stats.gamma.pdf(t, 3) / GMASS, 0.0),
        0,
        9,
        ref=GREF,
    )


def generic_tail(ax, a, b, y, h, c):
    """The generic distribution with the tail beyond `GEN_C` shaded and marked by a dashed line."""
    lo, hi = 0, 9
    curve(ax, a, b, y, h, c, lambda t: stats.gamma.pdf(t, 3), lo, hi, ref=GREF)
    t = np.linspace(GEN_C, hi, 200)
    xs = a + (t - lo) / (hi - lo) * (b - a)
    ax.fill_between(xs, y, y + stats.gamma.pdf(t, 3) / GREF * h, color=c, alpha=0.6, lw=0, zorder=3)
    xc = a + (GEN_C - lo) / (hi - lo) * (b - a)
    ax.plot([xc, xc], [y, y + h], color=INK, lw=1.6, ls=(0, (3, 3)), zorder=5)


# A "fn" row may end with the color of its function key; it is FN_QUERY here.
QUERIES = [
    (
        "fn",
        r"$X|_{[a,b]}$",
        (GENERIC, generic_x, r"$X$"),
        (GENERIC, generic_truncated, r"$X|_{[a,b]}$"),
        FN_QUERY,
    ),
    (
        "fn",
        r"$P(X\!>\!c)$",
        (GENERIC, generic_tail, r"$X$"),
        (INK, probability(stats.gamma.sf(GEN_C, 3)), r"$\mathrm{probability}$"),
        FN_QUERY,
    ),
    (
        "fn",
        (r"$X\,|\,Y\!=\!y$", r"$X,\ \ Y\ \mathrm{jointly}\ \mathcal{N}$"),
        (NORMAL, normal(), LABEL["N"]),
        (NORMAL, normal(0.8, 0.6), LABEL["N"]),
        FN_QUERY,
    ),
    (
        "fn",
        (r"$X\,|\,Y\!>\!c$", r"$X,\ \ Y\ \mathrm{finite}$"),
        (CATEGORICAL, dice(_die, 11 / 36), LABEL["Cat"]),
        (CATEGORICAL, dice(_die_given_sum_at_least_eight, 11 / 36), LABEL["Cat"]),
        FN_QUERY,
    ),
]


def mixture_of(first, second, sd, lo=-4, hi=4):
    """Return a key-drawing function for a half-and-half mixture of two Normals with deviation `sd`."""
    return lambda ax, a, b, y, h, c: curve(
        ax,
        a,
        b,
        y,
        h,
        c,
        lambda t: 0.5 * stats.norm.pdf(t, first, sd) + 0.5 * stats.norm.pdf(t, second, sd),
        lo,
        hi,
    )


# A half-and-half mixture of N(-1.2, 0.8) and N(1.4, 0.8): two humps of equal height.
mixture = mixture_of(-1.2, 1.4, 0.8)


# Choosing one of two distributions at random, with given odds.
MIXTURES = [
    (
        "op",
        (NORMAL, normal(-1.2, 0.8), r"$X$"),
        r"$\mathrm{mix}$",
        MIXTURE,
        (NORMAL, normal(1.4, 0.8), r"$Y$"),
        (MIXTURE, mixture, LABEL["Mix"]),
    ),
    # An independent X is combined with every component: shifted here, scaled below,
    # and the minimum or maximum is taken component by component. Each needs the
    # components to have an exact rule for X.
    (
        "op",
        (MIXTURE, mixture, LABEL["Mix"]),
        r"$+$",
        OP_ADD,
        (NORMAL, normal(1.0, 0.6), r"$X$"),
        (MIXTURE, mixture_of(-0.2, 2.4, 1.0, -4, 5), LABEL["Mix"]),
    ),
    (
        "op",
        (MIXTURE, mixture_of(-0.8, 1.0, 0.7), LABEL["Mix"]),
        r"$\times$",
        OP_MUL,
        (LOGNORMAL, lognorm(0.4, LREF), r"$X$"),
        (MIXTURE, mixture_of(-1.4, 1.8, 1.0, -4, 5), LABEL["Mix"]),
    ),
    (
        "op",
        (MIXTURE, mixture_of(-1.0, 1.2, 0.8), LABEL["Mix"]),
        r"$\min$",
        OP_ADD,
        (EXPON, expon(1.0, ref=1.5), r"$X$"),
        (MIXTURE, mixture_of(-1.6, 0.6, 0.7, -4, 5), LABEL["Mix"]),
    ),
    (
        "op",
        (MIXTURE, mixture_of(-1.0, 1.2, 0.8), LABEL["Mix"]),
        r"$\max$",
        OP_SUB,
        (EXPON, expon(1.0, ref=1.5), r"$X$"),
        (MIXTURE, mixture_of(0.0, 2.0, 0.7, -4, 5), LABEL["Mix"]),
    ),
    # exp, log and abs act on every component too. Truncation needs no row of its
    # own: it is the generic truncation row, which reweights the components.
    (
        "fn",
        r"$\exp X,\ \log X,\ |X|$",
        (MIXTURE, mixture_of(-1.0, 1.2, 0.8), LABEL["Mix"]),
        (MIXTURE, mixture_of(-0.6, 1.4, 0.7, -4, 5), LABEL["Mix"]),
        FN_FUNCTION,
    ),
]
fit_rng = np.random.default_rng(7)


def data_hist(shape):
    """Return a key-drawing function that shows a sample from a Lognormal(`shape`) as a histogram."""

    def draw(ax, a, b, y, h, c):
        """Draw the histogram of observed values."""
        s = stats.lognorm.rvs(shape, size=40000, random_state=fit_rng)
        hist(ax, a, b, y, h, c, s[s < 3.5], nbins=22)

    return draw


def brackets(ax, a, b, y, h, c):
    """Draw counts in value ranges, as wide bars with no gaps and an open last range."""
    edges = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
    mass = np.diff(stats.gamma.cdf(edges, 2.2, scale=0.7))
    dens = mass / np.diff(edges)
    dens = dens / dens.max()
    span = edges[-1]
    for lo_, hi_, d in zip(edges[:-1], edges[1:], dens, strict=True):
        ax.add_patch(
            plt.Rectangle(
                (a + lo_ / span * (b - a) + 2, y),
                (hi_ - lo_) / span * (b - a) - 4,
                d * h,
                fc=c,
                ec="none",
                zorder=3,
            )
        )


def two_quantiles(ax, a, b, y, h, c):
    """Draw a Normal with dashed lines at its 10th and 90th percentiles."""
    normal()(ax, a, b, y, h, c)
    for q in stats.norm.ppf([0.1, 0.9]):
        xq = a + (q + 4) / 8 * (b - a)
        ax.plot([xq, xq], [y, y + h * 0.85], color=INK, lw=1.6, ls=(0, (3, 3)), zorder=5)


def two_hump_data(ax, a, b, y, h, c):
    """Draw a sample with two clusters as a histogram."""
    first = fit_rng.normal(-1.2, 0.8, 20000)
    second = fit_rng.normal(1.4, 0.8, 20000)
    hist(ax, a, b, y, h, c, np.concatenate([first, second]), nbins=22)


def two_hump_counts(ax, a, b, y, h, c):
    """Draw the masses of a half-and-half mixture of two Poissons."""

    def mass(k):
        """Return the probability of `k` under the mixture."""
        return 0.5 * stats.poisson.pmf(k, 3) + 0.5 * stats.poisson.pmf(k, 11)

    bars(ax, a, b, y, h, c, mass, np.arange(0, 19))


# Fitting a named distribution, or a mixture, to observations.
FITTING = [
    (
        "fn",
        r"$\mathrm{fit}$",
        (SAMPLES, data_hist(0.5), r"$\mathrm{data}$"),
        (MUTED, lambda ax, a, b, y, h, c: generic_x(ax, a, b, y, h, c), r"$X$"),
        FN_QUERY,
    ),
    (
        "fn",
        r"$\mathrm{fit\_brackets}$",
        (SAMPLES, brackets, r"$\mathrm{counts}$"),
        (MUTED, lambda ax, a, b, y, h, c: generic_x(ax, a, b, y, h, c), r"$X$"),
        FN_QUERY,
    ),
    (
        "fn",
        r"$\mathrm{from\_quantiles}$",
        (SAMPLES, two_quantiles, r"$p_{10},\,p_{90}$"),
        (MUTED, lambda ax, a, b, y, h, c: generic_x(ax, a, b, y, h, c), r"$X$"),
        FN_QUERY,
    ),
    # A mixture is fitted to values or to counts with two or more clusters.
    (
        "fn",
        r"$\mathrm{Mixture.fit}$",
        (SAMPLES, two_hump_data, r"$\mathrm{data}$"),
        (MIXTURE, mixture, LABEL["Mix"]),
        FN_QUERY,
    ),
    (
        "fn",
        r"$\mathrm{Mixture.fit}$",
        (SAMPLES, two_hump_counts, r"$\mathrm{counts\ of\ events}$"),
        (MIXTURE, two_hump_counts, LABEL["Mix"]),
        FN_QUERY,
    ),
]
# A random number N of independent terms added up. Each row reads: the count, the
# term, the total.
RANDOM_SUMS = [
    (
        "op",
        (POISSON, pois(5, 0.35), r"$N\sim\mathrm{Pois}(\lambda)$"),
        r"$\mathrm{of}$",
        OP_ADD,
        (BINOMIAL, binom(1, 0.3, 0.7), r"$X\sim\mathrm{Bin}(1,q)$"),
        (POISSON, pois(1.5, 0.35), r"$S\sim\mathrm{Pois}(\lambda q)$"),
    ),
    (
        "op",
        (BINOMIAL, binom(10, 0.5, 0.35), r"$N\sim\mathrm{Bin}(n,p)$"),
        r"$\mathrm{of}$",
        OP_ADD,
        (BINOMIAL, binom(1, 0.3, 0.7), r"$X\sim\mathrm{Bin}(1,q)$"),
        (BINOMIAL, binom(10, 0.15, 0.35), r"$S\sim\mathrm{Bin}(n,pq)$"),
    ),
    (
        "op",
        (NEGBIN, nbinom(2, 0.5, 0.6), r"$N\sim\mathrm{NegBin}(r,p)$"),
        r"$\mathrm{of}$",
        OP_ADD,
        (BINOMIAL, binom(1, 0.3, 0.7), r"$X\sim\mathrm{Bin}(1,q)$"),
        (
            NEGBIN,
            nbinom(2, 0.5 / (0.5 + 0.3 * 0.5), 0.6),
            r"$S\sim\mathrm{NegBin}(r,p^{\prime})$",
        ),
    ),
    (
        "op",
        (BINOMIAL, binom(3, 0.5, 0.35), r"$N\sim\mathrm{Bin}(n,p)$"),
        r"$\mathrm{of}$",
        OP_ADD,
        (CATEGORICAL, dice(_one_or_two, 0.5), r"$X\sim\mathrm{Cat}$"),
        (CATEGORICAL, random_sum_of_coin_flips_and_faces(), r"$S\sim\mathrm{Cat}$"),
    ),
    (
        "op",
        (POISSON, pois(4), r"$N\sim\mathrm{Pois}$"),
        r"$\mathrm{of}$",
        OP_ADD,
        (LOGNORMAL, lognorm(0.6), r"$X\sim\mathrm{LogN}$"),
        (SAMPLES, poisson_sum_of_lognormals, r"$\mathrm{pdf\ on\ a\ grid}$"),
    ),
]
NUMERIC_SUMS = [
    (
        "op",
        (GAMMA, gamma(2, 1), LABEL["Ga"]),
        r"$+$",
        OP_ADD,
        (LOGNORMAL, lognorm(0.6), LABEL["L"]),
        (SAMPLES, gamma_plus_lognormal, r"$\mathrm{pdf\ on\ a\ grid}$"),
    ),
]
FALLBACK = [
    (
        "op",
        (BETA, beta(2, 5), LABEL["G"]),
        r"$\times$",
        OP_MUL,
        (POISSON, pois(4), LABEL["P"]),
        (SAMPLES, samples, r"$\mathrm{samples}$"),
    ),
]
# The infographic is three images, each a single column so that its text stays
# readable at the width of a README. A group is (heading, rows, lines of text
# under the heading).
INFOGRAPHICS = {
    "algebra-combining": [
        ("Sums of independent variables", SUMS, []),
        (
            "Sums with no closed form",
            NUMERIC_SUMS,
            [
                r"Any sum or difference of independent named variables, scaled or shifted, gets a",
                r"$\mathrm{pdf}$, $\mathrm{cdf}$ and quantile from an FFT convolution, with a stated error bound.",
                r"A sum of LogNs can also be approximated by one LogN.",
            ],
        ),
        ("Products and quotients", PRODUCTS, []),
        ("Special cases", SPECIAL, []),
        ("The same variable, reused", SAME, []),
    ],
    "algebra-transforming": [
        (
            "With a constant",
            CONSTANT,
            [
                r"$\log X$ takes a LogN back to a Normal.",
                r"$c\,\div$ takes an InvGamma$(\alpha,\beta)$ back to a Gamma$(\alpha,c/\beta)$.",
            ],
        ),
        ("Functions", FUNCTIONS, [r"$\log X$ takes a Pareto$(\alpha,1)$ back to a Gamma$(1,1/\alpha)$."]),
        (
            "Minimum and maximum",
            EXTREMA,
            [r"The Beta rules hold on any shared interval $[a,b]$, Uniforms included."],
        ),
    ],
    "algebra-inference": [
        ("Conditioning and probabilities", QUERIES, []),
        (
            "Mixtures",
            MIXTURES,
            [
                r"Also for $-$, $\div$ and powers. A mixture stays exact only when",
                "every component has an exact rule for the operation.",
            ],
        ),
        (
            "Random sums",
            RANDOM_SUMS,
            [
                r"$S=X_1+\cdots+X_N$ adds up a random number $N$ of independent copies of $X$.",
                r"Read each row as: $N$ copies of $X$ add up to $S$.",
                r"$p^{\prime}=p/(p+q(1-p))$. The Cat row also holds for a PoisBin or Cat $N$.",
                r"Every other random sum gets a $\mathrm{cdf}$ and quantile from a series or an FFT,",
                r"with a stated error bound.",
            ],
        ),
        ("Fitting to data", FITTING, [r"$X$ is whichever family you choose."]),
        ("Everything else", FALLBACK, []),
    ],
}
INDEPENDENT = "Separate tiles are independent variables."


FOOTER_H = 50
ROOT = Path(__file__).resolve().parent.parent


def footer() -> str:
    """Return the infographic's footer: the package version and the copyright line."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    years = re.search(r"Copyright \(c\) ([0-9-]+)", (ROOT / "LICENSE").read_text())[1]
    start, _, end = years.partition("-")
    span = rf"{start}\text{{-}}{end}" if end else start
    name = r"distribution\text{-}algebra"
    return (
        rf"$\mathrm{{{name}\ v{project['version']}}}"
        rf"\quad\cdot\quad\copyright\ \mathrm{{{span}\ Vaibhav\ Karve}}$"
    )


def header(ax, width, top):
    """Draw the logo, name, tagline and an example rule in the `HEADER_H` below `top`."""
    logo_c(ax, 40, top - 300, 0.72)
    label(ax, 340, top - 135, "distribution-algebra", INK, 52, 1.2, va="baseline", ha="left")
    label(
        ax, 344, top - 205, "a calculator for random variables", MUTED, 26, 0.8,
        va="baseline", ha="left",
    )
    eq = (
        r"$X \sim \mathcal{N}(\mu_1, \sigma_1^2),\ \ Y \sim \mathcal{N}(\mu_2, \sigma_2^2)\ \ "
        r"\Longrightarrow\ \ X + Y \sim \mathcal{N}(\mu_1 + \mu_2,\ \sigma_1^2 + \sigma_2^2)$"
    )
    label(ax, width / 2, top - 345, eq, INK, 20, 0.5)


HEADER_H = 370


def draw_row(ax, x, ky, row):
    """Draw one rule with its left edge at `x` and its keys standing on `ky`."""
    kind, cy = row[0], ky + KEY_H / 2
    special = {"lin": linear_combination, "pow": power_product, "const": with_constant}
    if kind in special:
        special[kind](ax, x, ky, cy, *row[1:])
        return
    if kind == "op":
        _, lhs, symbol, symbol_color, rhs, res, *note = row
        if note:
            label(ax, x + ROW_W / 2, ky - 30, note[0], INK, 20, 0.8)
        key(ax, x, ky, *lhs)
        op(ax, x + KEY_W + GAP / 2, cy, symbol, symbol_color)
    else:
        _, text, rhs, res, *fn_color = row
        if text is not None:
            text, note = text if isinstance(text, tuple) else (text, None)
            fn_key(
                ax,
                x + KEY_W + GAP - 122,
                cy,
                text,
                fn_color[0] if fn_color else FN_SAME,
                note=note,
            )
    key(ax, x + KEY_W + GAP, ky, *rhs)
    glyph(ax, x + 2 * KEY_W + 1.5 * GAP, cy, "=", 16, INK, 3.6)
    key(ax, x + 2 * (KEY_W + GAP), ky, *res)


def noted(row):
    """Return True if a row has a note written below it, and so needs extra height."""
    return row[0] == "pow" or (row[0] == "op" and len(row) > 6)


def infographic(path: Path) -> None:
    """Draw one of the README infographics of exact rules and save it to `path`.

    Each row reads `key op key = key` (or `function key = key`). The name of the
    file picks its groups from `INFOGRAPHICS`; every image has the header.
    """
    groups = INFOGRAPHICS[path.stem]
    width = ROW_W + 2 * 70
    head_h = HEADER_H
    body = sum(
        HEAD + LINE * len(lines) + PITCH * len(rows) + NOTE_ROOM * sum(map(noted, rows))
        for _, rows, lines in groups
    )
    height = head_h + 80 + body + 30 + FOOTER_H
    fig, ax = canvas(width / 100, height / 100)
    y = height
    if head_h:
        header(ax, width, y)
        y -= head_h
    x = 70
    label(ax, width / 2, y - 40, INDEPENDENT, INK, 22, 0.7)
    y -= 80
    for title, rows, lines in groups:
        label(ax, x, y - 50, title, INK, 26, 0.9, ha="left", va="baseline")
        ax.plot([x, width - x], [y - 68, y - 68], color=HAIRLINE, lw=1.6)
        for i, line in enumerate(lines):
            label(ax, x, y - 100 - LINE * i, line, INK, 20, 0.8, ha="left")
        y -= HEAD + LINE * len(lines)
        for row in rows:
            draw_row(ax, x, y - KEY_H - 10, row)
            y -= PITCH + (NOTE_ROOM if noted(row) else 0)
    label(ax, width / 2, 45, footer(), MUTED, 16, 0.4)
    save(fig, path, dpi=110, facecolor=PAPER)


# The AI:W mark from https://0rwx.com/ (CC0), copied from its SVG. Its letters
# use only M, L and Z commands, in a 1000 x 1000 box with y pointing down.
AI_W_LETTERS = (
    "M239.1 415.6L214.53 523.6L263.85 523.6L239.1 415.6Z"
    "M207.29 367.88L271.1 367.88L342.33 631.78L290.19 631.78L273.92 566.56"
    "L204.11 566.56L188.2 631.78L136.05 631.78L207.29 367.88Z"
    "M377.01 413.84L377.01 367.88L534.14 367.88L534.14 413.84L481.65 413.84"
    "L481.65 585.83L534.14 585.83L534.14 631.78L377.01 631.78L377.01 585.83"
    "L429.5 585.83L429.5 413.84L377.01 413.84Z"
    "M568.88 406.05L627.74 406.05L627.74 470.57L568.88 470.57L568.88 406.05"
    "Z"
    "M568.88 529.08L627.74 529.08L627.74 593.95L568.88 593.95L568.88 529.08"
    "Z"
    "M640.74 367.88L686.34 367.88L705.25 561.61L728.05 436.29L771.36 436.29"
    "L797.87 561.61L812.72 367.88L858.68 367.88L828.28 631.78L779.67 631.78"
    "L749.62 493.2L721.51 631.78L673.26 631.78L640.74 367.88Z"
)


def ai_w(path: Path) -> None:
    """The AI:W mark on a paper disc, so one image reads on light and dark pages."""
    fig, ax = canvas(10, 10)
    fig.patch.set_alpha(0)
    ax.add_patch(plt.Circle((500, 500), 500, fc=PAPER, ec="none"))
    ax.add_patch(plt.Circle((500, 500), 452.3, fc="none", ec=INK, lw=48.7 * 0.72))
    verts, codes = [], []
    for cmd, nums in re.findall(r"([MLZ])([^MLZ]*)", AI_W_LETTERS):
        if cmd == "Z":
            verts.append(verts[-1])
            codes.append(MplPath.CLOSEPOLY)
            continue
        xy = [float(v) for v in nums.split()]
        verts.append((xy[0], 1000 - xy[1]))
        codes.append(MplPath.MOVETO if cmd == "M" else MplPath.LINETO)
    ax.add_patch(PathPatch(MplPath(verts, codes), fc=INK, ec="none"))
    save(fig, path, dpi=32, transparent=True)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "docs" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    logo(out / "logo.svg")
    banner(out / "banner.png")
    for name in INFOGRAPHICS:
        infographic(out / f"{name}.png")
    ai_w(out / "ai-w.png")
