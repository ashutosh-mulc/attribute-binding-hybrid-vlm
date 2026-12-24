import numpy as np, json
from figstyle import *
from PIL import Image
setup()
q = np.load("/home/claude/bind/cache/qual_maps.npz"); phr = json.load(open("/home/claude/bind/cache/qual_phr.json"))
rows = [0, 2]
fig, axs = plt.subplots(len(rows), 5, figsize=(FULL_W, 2.75), gridspec_kw={"wspace": 0.06, "hspace": 0.38})
for r, b in enumerate(rows):
    img = q[f"img_{b}"]; ax = axs[r, 0]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    M = q[f"maps_{b}"]; lo, hi = M.min(), M.max()
    pooled = q[f"pooled_{b}"]
    for j in range(4):
        ax = axs[r, j + 1]
        m = np.array(Image.fromarray(((M[j] - lo) / (hi - lo) * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)) / 255.0
        ax.imshow(img, alpha=1.0); ax.imshow(m, cmap="magma", alpha=0.62, vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
        p = phr[str(b)][j]
        w = "bold" if j >= 2 and pooled[j] == pooled[2:].max() else "normal"
        ax.set_title("\u201c" + p + "\u201d\npooled cos = %.3f" % pooled[j], fontsize=6.6, fontweight=w, pad=2.0, linespacing=1.1)
save(fig, "fig_teaser_maps")
