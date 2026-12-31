"""Motivation figures. All of them are simulations of the gated delta rule; no language model is involved."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from . import toys
from .style import COLUMN, CORAL, FULL, HEAT, INK, SEA, frame, letter, use


WARMC, COOLC = "#EC4E4B", "#19A7A8"


def order_glyph(fig, x, y, first, second, H):
    """Which group was written first, as two dots and an arrow, reading downwards."""
    w, h = 0.10, 0.44
    ax = fig.add_axes([x, y - h / H / 2, w / FULL * 1.4, h / H]); ax.set_xlim(-0.7, 0.7), ax.set_ylim(-2.2, 2.2), ax.set_aspect("equal"), ax.axis("off")
    ax.add_patch(Circle((0, 1.45), 0.42, color=first)); ax.add_patch(Circle((0, -1.45), 0.42, color=second))
    ax.add_patch(FancyArrowPatch((0, 0.85), (0, -0.85), arrowstyle="-|>", mutation_scale=6, lw=0.9, color=INK, shrinkA=0, shrinkB=0))


def weave_figure(path):
    use()
    pics = toys.weaves()
    cases = [("apart", "1", "Apart"), ("cross", "2", "Crossing"), ("fade", "3", "Fading"), ("ghost", "4", "Fading + strength")]
    H = 2.86
    fig = plt.figure(figsize=(FULL, H))
    pw, ph, gx, gy, x0, top = 1.075, 1.075, 0.045, 0.045, 0.155, 0.235           # inches
    X = lambda v: v / FULL
    Y = lambda v: 1 - v / H                                                       # measured from the top
    ymax = max(np.linalg.norm(a - b, axis=-1).mean(0).max() for a, b in pics.values())
    for j, (k, num, head) in enumerate(cases):
        ab, ba = pics[k]
        x = x0 + j * (pw + gx)
        fig.text(X(x + pw / 2), Y(top - 0.055), head, fontsize=9, ha="center", va="bottom")
        for i, im in enumerate((ab, ba)):
            ax = fig.add_axes([X(x), Y(top + (i + 1) * ph + i * gy), X(pw), ph / H])
            ax.imshow(np.clip(toys.BG + im, 0, 1), origin="lower", interpolation="bicubic", aspect="auto"); frame(ax, "white", 0.0)
        d = np.linalg.norm(ab - ba, axis=-1)
        y = top + 2 * ph + 2 * gy
        ax = fig.add_axes([X(x), Y(y + 0.32), X(pw), 0.32 / H])
        ax.imshow(d[int(0.60 * d.shape[0]) : int(0.90 * d.shape[0])], origin="lower", cmap="inferno", vmin=0, vmax=1.0, aspect="auto", interpolation="bicubic"); frame(ax, "white", 0.0)
        blind = d.max() < 0.03
        if blind:
            ax.text(0.5, 0.5, "no difference", transform=ax.transAxes, color="#C9CED6", fontsize=8.5, ha="center", va="center", style="italic")
    order_glyph(fig, 0.0, Y(top + ph / 2), COOLC, WARMC, H); order_glyph(fig, 0.0, Y(top + 1.5 * ph + gy), WARMC, COOLC, H)
    fig.text(X(0.075), Y(top + 2 * ph + 2 * gy + 0.16), "change", fontsize=8, rotation=90, ha="center", va="center")
    # right: where order hides, and why
    rx, rw, rh, c0 = x0 + 4 * (pw + gx) + 0.345, 1.09, 0.86, 1.42
    c, f, Z = toys.order_landscape()
    ax = fig.add_axes([X(rx), Y(top + rh), X(rw), rh / H])
    ax.imshow(Z, origin="lower", extent=(0, 1, 0, 1), cmap=SEA, vmin=0, vmax=0.72, interpolation="bicubic", aspect="auto")
    ax.contour(c, f, Z, levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], colors="white", linewidths=0.45, alpha=0.9)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 1], ["0", "1"]); ax.set_xlabel("overlap", labelpad=0.5); ax.set_ylabel("fading", labelpad=-3)
    ax.plot(0.03, 0.04, "*", ms=9, color=CORAL, mec="white", mew=0.5, clip_on=False, zorder=5); ax.text(0.13, 0.10, "blind", fontsize=8, color="#B23A1B", va="center")
    s, a, M, prod = toys.valley()
    ax = fig.add_axes([X(rx), Y(top + c0 + rh), X(rw), rh / H])
    ax.imshow(np.sqrt(M), origin="lower", extent=(s[0], s[-1], a[0], a[-1]), cmap=HEAT.reversed(), vmin=0, vmax=1.25, aspect="auto", interpolation="bicubic")
    ss = np.linspace(prod / a[-1], s[-1], 200); ax.plot(ss, prod / ss, color="white", lw=1.0, ls=(0, (4, 2)))
    for xx, col in ((0.72, COOLC), (1.9, WARMC)):
        ax.plot(xx, prod / xx, "o", ms=5.5, color=col, mec="white", mew=0.9, zorder=5)
    ax.text(0.92, 0.80, "recent, weak", color="white", fontsize=8, va="center"); ax.text(1.78, 0.44, "old, strong", color="white", fontsize=8, ha="center", va="bottom")
    ax.set_xticks([1, 2], ["1", "2"]); ax.set_yticks([0.2, 1], ["0.2", "1"]); ax.set_xlabel("strength when written", labelpad=0.5); ax.set_ylabel("share left", labelpad=-9)
    fig.text(X(rx + rw / 2), Y(top - 0.055), "Order signal", fontsize=9, ha="center", va="bottom")
    fig.text(X(rx + rw / 2), Y(top + c0 - 0.05), "One state, many pasts", fontsize=9, ha="center", va="bottom")
    letter(fig, 0.0, 1.0, "a"); letter(fig, X(rx - 0.25), 1.0, "b"); letter(fig, X(rx - 0.25), Y(top + c0 - 0.21), "c")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    return fig


def _knn_accuracy(X, y, k=25):
    from scipy.spatial import cKDTree
    X = (X - X.mean(0)) / X.std(0)
    tr = np.arange(len(X)) % 2 == 0
    _, idx = cKDTree(X[tr]).query(X[~tr], k=k)
    return ((y[tr][idx].mean(1) > 0.5) == y[~tr]).mean()


def _cloud(ax, xy, colour, lim, n=140):
    from scipy.stats import gaussian_kde
    g = np.linspace(*lim, n); GX, GY = np.meshgrid(g, g)
    z = gaussian_kde(xy.T, bw_method=0.24)(np.stack([GX.ravel(), GY.ravel()])).reshape(GX.shape); z /= z.max()
    from matplotlib.colors import to_rgb
    rgba = np.ones((*z.shape, 4)); rgba[..., :3] = to_rgb(colour); rgba[..., 3] = np.clip(z, 0, 1) ** 0.6 * 0.85
    ax.imshow(rgba, extent=(*lim, *lim), origin="lower", interpolation="bicubic", aspect="equal", zorder=2)
    ax.contour(GX, GY, z, levels=[0.08, 0.3, 0.65], colors=[colour], linewidths=0.6, zorder=3)


def marks_figure(path):
    """Column figure: the carried memory leaves order ambiguous, the marks settle it."""
    use()
    H, side = 1.72, 1.13
    fig = plt.figure(figsize=(COLUMN, H))
    R = toys.histories()
    first = R[:, 0]
    for x, l, t, cols, lim, xl, yl in ((0.33, "a", "Carried memory", (1, 2), (0, 2.3), "memory of A", "memory of B"),
                                       (1.88, "b", "Marks", (3, 4), (-0.16, 1.04), "trace of A in B", "trace of B in A")):
        ax = fig.add_axes([x / COLUMN, 0.36 / H, side / COLUMN, side / H])
        for o, col in ((0, "#0E8F92"), (1, WARMC)):
            _cloud(ax, R[first == o][:, cols], col, lim)
        ax.set_xlim(*lim), ax.set_ylim(*lim), ax.set_xlabel(xl, labelpad=1), ax.set_ylabel(yl, labelpad=1)
        tk = [0, 1, 2] if lim[1] > 2 else [0, 1]
        ax.set_xticks(tk, map(str, tk)), ax.set_yticks(tk, map(str, tk))
        ax.text(0.96, 0.95, f"{_knn_accuracy(R[:, cols], first):.0%} right", transform=ax.transAxes, ha="right", va="top", fontsize=8)
        if l == "b":
            ax.text(0.60, 0.13, "A first", color="#005C66", fontsize=8.5, ha="center", va="bottom"), ax.text(0.13, 0.58, "B first", color="#B3262E", fontsize=8.5, ha="left", va="center")
        letter(fig, (x - 0.31) / COLUMN, 0.995, l), fig.text((x + side / 2) / COLUMN, 0.985, t, fontsize=9, va="top", ha="center")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    return fig


def build(out="figures", ext="pdf"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    a, b = out / f"fig1_weave.{ext}", out / f"fig2_marks.{ext}"
    return weave_figure(a), marks_figure(b)
