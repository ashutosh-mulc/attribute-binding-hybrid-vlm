"""Write the paper's result figures (figures/fig_t1.pdf, figures/fig_t2.pdf) from the saved summaries.
No number in a figure is typed by hand.
  uv run -q --no-project --with matplotlib --with numpy python paper_v4_math/paper/make_figures.py

Colours are slots 1 and 2 of the validated categorical palette of the dataviz skill (light surface). The two series also
differ in marker shape, so the figures stay readable in grayscale print."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "experiments", "results")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0, "pdf.fonttype": 42,
    "legend.frameon": False, "legend.fontsize": 7.5,
})


def style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def point(ax, y, b, color, marker, label=None):
    m, lo, hi = b
    ax.plot([lo, hi], [y, y], color=color, linewidth=1.4, solid_capstyle="round", zorder=3)
    ax.plot([m], [y], marker=marker, color=color, markersize=4.6, markeredgecolor="white", markeredgewidth=0.6,
            linestyle="none", zorder=4, label=label)


def fig_t1():
    """All 16 sets of open channels (T1b, which contains T1's seven configurations) and the Shapley shares."""
    A = json.load(open(os.path.join(EXP, "T1b", "t1b_summary.json")))["analysis"]
    H, Hp = A["recall"]["H"], A["pair"]["H"]
    keys = sorted(H, key=lambda k: -H[k][0])  # descending recall effect

    def lab(k):
        return "none" if k == "o_none" else "$" + r"\,".join(k[2:]) + "$"

    n = len(keys)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.15), gridspec_kw={"width_ratios": [2.1, 1]})
    for i, k in enumerate(keys):
        y = n - 1 - i
        if "y" in k[2:] and "z" in k[2:]:
            ax.axhspan(y - 0.5, y + 0.5, color="#f1f1f1", zorder=0, linewidth=0)
        point(ax, y + 0.17, H[k], BLUE, "o", "question about the first image" if i == 0 else None)
        point(ax, y - 0.17, Hp[k], ORANGE, "s", "question about the last image" if i == 0 else None)
    ax.axvline(0, color=INK2, linewidth=0.7, zorder=2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab(k) for k in keys][::-1], fontsize=7.5)
    ax.set_xlabel(r"order effect $H$ (mean and 95% interval, 30 scenes)")
    ax.set_xlim(-3.9, 6.3)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_title("open channels", fontsize=7.5, color=INK2, loc="left", pad=3)
    style(ax)
    ax.text(4.95, n - 1.5 - 0.5, "$y$ and $z$\nboth open", fontsize=7.5, color=INK2, va="center", ha="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), handletextpad=0.3, borderaxespad=0.1)
    for j, c in enumerate("yzpa"):
        y = 3 - j
        point(bx, y + 0.17, A["recall"]["shapley"][c], BLUE, "o")
        point(bx, y - 0.17, A["pair"]["shapley"][c], ORANGE, "s")
    bx.axvline(0, color=INK2, linewidth=0.7, zorder=2)
    bx.set_yticks(range(4))
    bx.set_yticklabels([f"${c}$" for c in "yzpa"][::-1])
    bx.set_ylim(-0.6, 3.6)
    bx.set_xlim(-3, 3)
    bx.set_xlabel(r"Shapley share of $H$")
    bx.set_title("channel", fontsize=7.5, color=INK2, loc="left", pad=3)
    style(bx)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(os.path.join(OUT, "fig_t1.pdf"))
    plt.close(fig)


def fig_t2():
    d = json.load(open(os.path.join(EXP, "T2", "t2_summary.json")))["rules"]
    rows = [("rw", "all (0–23)"), ("rw_early", "0–7"), ("rw_mid", "8–15"), ("rw_late", "16–23"), ("rw_rest", "8–23")]
    n = len(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.05, 1.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    for i, (k, _) in enumerate(rows):
        y = n - 1 - i
        point(a1, y + 0.16, d["rho"][k], BLUE, "o", "no mask" if i == 0 else None)
        point(a1, y - 0.16, d["rho_R6"][k], ORANGE, "s", "question mask" if i == 0 else None)
        point(a2, y, d["sep_cost"][k], INK, "D")
    for ax in (a1, a2):
        ax.axvline(0, color=INK2, linewidth=0.7, zorder=2)
        style(ax)
        ax.set_ylim(-0.6, n - 0.4)
    a1.axvline(1, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
    a1.set_yticks(range(n))
    a1.set_yticklabels([lab for _, lab in rows][::-1])
    a1.set_xlim(-0.2, 1.4)
    a2.set_xlim(-0.2, 1.05)
    a1.set_xlabel(r"harm removed, $\rho$")
    a2.set_xlabel("separation lost")
    a1.set_ylabel("DeltaNet layers rewound", fontsize=7.5)
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(os.path.join(OUT, "fig_t2.pdf"))
    plt.close(fig)


def fig_r():
    """R battery (held-out scenes, 0.8B and 4B): which part of the second image carries the mark, and what closing z removes."""
    R = {sz: json.load(open(os.path.join(EXP, d, "r_rules.json"))) for sz, d in (("0.8B", "R08"), ("4B", "R4"))}
    style_ = {"0.8B": (BLUE, "o"), "4B": (ORANGE, "D")}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 1.45), gridspec_kw={"width_ratios": [1.35, 1]})
    rows = [("K_only", r"$K$ alone"), ("encoding_KWC", r"$K,W,C$"), ("state_only_WTC", r"all but $K$"), ("T_only", r"$T$ alone")]
    n = len(rows)
    for i, (k, _) in enumerate(rows):
        y = n - 1 - i
        for dy, sz in ((0.17, "0.8B"), (-0.17, "4B")):
            c, m = style_[sz]
            point(ax, y + dy, R[sz]["R3_mediators"][k], c, m, sz if i == 0 else None)
    ax.axvline(0, color=INK2, linewidth=0.7, zorder=2)
    ax.axvline(1, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for _, lab in rows][::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-0.2, 1.3)
    ax.set_xlabel(r"contrast restored, $H$(cell) / $H$(usual)")
    ax.set_title("parts taken from the usual pass", fontsize=7.5, color=INK2, loc="left", pad=3)
    style(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), handletextpad=0.3, borderaxespad=0.1)
    labels = [("0.8B", "single_image_ratio", "single image"), ("0.8B", "order_ratio", "order"),
              ("4B", "single_image_ratio", "single image"), ("4B", "order_ratio", "order")]
    for i, (sz, k, lab) in enumerate(labels):
        c, m = style_[sz]
        point(bx, 3 - i, R[sz]["R1_competence"][k], c, m)
    bx.set_yticks(range(4))
    bx.set_yticklabels([f"{sz}, {lab}" for sz, _, lab in labels][::-1])
    bx.set_ylim(-0.6, 3.6)
    bx.set_xlim(0, 0.7)
    bx.axhline(1.5, color=GRID, linewidth=0.8, zorder=1)
    bx.set_xlabel(r"share of the usual contrast left with $z$ closed")
    bx.set_title("closing the question's state", fontsize=7.5, color=INK2, loc="left", pad=3)
    style(bx)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(os.path.join(OUT, "fig_r.pdf"))
    plt.close(fig)


def fig_s():
    """What the second image's key-value entries restore: the first-image contrast against the sensitivity to the words."""
    S = os.path.join(EXP, "S")
    runs = [("0.8B scenes", "SL08"), ("2B scenes", "SL2"), ("4B scenes", "SL4"), ("0.8B photos", "SN08"), ("4B photos", "SN4")]
    R = {j: json.load(open(os.path.join(S, j, "s_rules.json"))) for _, j in runs}
    parts = [("K", "K", "K", BLUE, "o", r"$K$ (all entries)"), ("S", "S", "S", INK2, "^", "states alone"),
             ("Kk", "keys", "keys", ORANGE, "s", "keys alone"), ("Kv", "values", "values", "#2a9d8f", "D", "values alone")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 1.75), sharey=True)
    n = len(runs)
    for i, (name, j) in enumerate(runs):
        y = n - 1 - i
        for q, (kf, ks, _, col, mk, lab) in enumerate(parts):
            dy = 0.27 - 0.18 * q
            point(ax, y + dy, R[j]["frac_recall"][kf], col, mk, lab if i == 0 else None)
            point(bx, y + dy, R[j]["L6"][ks], col, mk)
    for a in (ax, bx):
        a.axvline(0, color=INK2, linewidth=0.7, zorder=2)
        a.axvline(1, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
        style(a)
        a.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([name for name, _ in runs][::-1])
    ax.set_xlim(-0.2, 1.45)
    bx.set_xlim(-0.2, 1.45)
    ax.set_xlabel("share of the first-image contrast restored")
    bx.set_xlabel("share of the sensitivity to the words returned")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), handletextpad=0.3, borderaxespad=0.1, fontsize=6.5)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(os.path.join(OUT, "fig_s.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_t1()
    fig_t2()
    fig_r()
    fig_s()
    print("wrote figures/fig_t1.pdf, fig_t2.pdf and fig_r.pdf")
