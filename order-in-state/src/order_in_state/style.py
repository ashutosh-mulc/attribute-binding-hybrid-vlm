import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

TEAL, CORAL, PLUM, GOLD, INK, GREY = "#007A87", "#EC5C38", "#6B2C6E", "#E9A820", "#17212B", "#6B6B6B"
# light to dark, lightness falls steadily, so the maps survive greyscale printing
HEAT = LinearSegmentedColormap.from_list("heat", ["#FFFDF7", "#FCE3B4", "#F7A969", "#E5603F", "#A92A5B", "#5A1B62", "#1D1038"])
SEA = LinearSegmentedColormap.from_list("sea", ["#FFFFFF", "#D3ECEA", "#8CCFCB", "#36A2A6", "#0B6F81", "#123F5C", "#0C1B33"])
FULL, COLUMN = 6.3, 3.03                      # ACL text width and column width, inches


def use():
    mpl.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "legend.frameon": False,
        "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "savefig.dpi": 400, "figure.dpi": 150, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def frame(ax, colour=INK, lw=0.8):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(colour), s.set_linewidth(lw)


def letter(fig, x, y, t):
    fig.text(x, y, t, fontsize=10, fontweight="bold", ha="left", va="top")
