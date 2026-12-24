import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"
GRAY, DARK = "#9a9a9a", "#333333"
COL_W, FULL_W = 3.03, 6.3
MODEL_NAMES = {"clip-b32": "CLIP B/32", "clip-b16": "CLIP B/16", "clip-l14": "CLIP L/14", "laion-b32": "LAION B/32",
               "metaclip-b32": "MetaCLIP B/32", "siglip-b16": "SigLIP B/16", "siglip2-b16": "SigLIP2 B/16"}
MODELS = ["clip-b32", "clip-b16", "clip-l14", "laion-b32", "metaclip-b32", "siglip-b16", "siglip2-b16"]

def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["TeX Gyre Termes", "DejaVu Serif"],
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 3.5, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "axes.edgecolor": DARK,
        "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "text.color": DARK})

def save(fig, name):
    fig.savefig(f"/home/claude/bind/figs/{name}.pdf"); fig.savefig(f"/home/claude/bind/figs/{name}.png", dpi=200)
    plt.close(fig)
