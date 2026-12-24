import numpy as np, json
from figstyle import *
from PIL import Image
import synth
setup()
R = json.load(open("/home/claude/bind/results/mech_image_clip-b32.json")); H = {k: np.array(v) for k, v in R["heat"].items()}
A = np.load("/home/claude/bind/cache/attn_img_clip-b32.npz"); A = [A[f"arr_{i}"] for i in range(len(A.files))]
items = synth.sample(8, seed=0)
fig = plt.figure(figsize=(FULL_W, 2.0))
sf = fig.subfigures(1, 2, width_ratios=[1.25, 1.0], wspace=0.0)
gl = sf[0].add_gridspec(1, 2, wspace=0.55); gr = sf[1].add_gridspec(2, 4, wspace=0.04, hspace=0.04)
ax = sf[0].add_subplot(gl[0])
im = ax.imshow(H["bind_energy"].T, aspect="auto", cmap="Blues", origin="lower")
ax.set_xlabel("image layer"); ax.set_ylabel("head"); ax.set_title("(a) swap energy written\nper head", loc="left", fontsize=6.8); ax.grid(False)
ax.set_xticks([0, 5, 11]); ax.set_xticklabels([1, 6, 12]); ax.set_yticks([0, 5, 11]); ax.set_yticklabels([1, 6, 12])
cb = sf[0].colorbar(im, ax=ax, fraction=0.06, pad=0.03); cb.ax.tick_params(labelsize=5)
ax = sf[0].add_subplot(gl[1])
ratio = H["bind_in_text_bind"] / R["random_frac"]
im = ax.imshow(ratio.T, aspect="auto", cmap="RdBu_r", vmin=0, vmax=2, origin="lower")
ax.set_xlabel("image layer"); ax.set_title("(b) overlap with text binding\nsubspace (1 = chance)", loc="left", fontsize=6.8); ax.grid(False)
ax.set_xticks([0, 5, 11]); ax.set_xticklabels([1, 6, 12]); ax.set_yticks([0, 5, 11]); ax.set_yticklabels([1, 6, 12])
cb = sf[0].colorbar(im, ax=ax, fraction=0.06, pad=0.03); cb.ax.tick_params(labelsize=5)
# top binding head CLS attention
l, h = np.unravel_index(H["bind_energy"].argmax(), H["bind_energy"].shape)
for k in range(4):
    for r in range(2):
        ax = sf[1].add_subplot(gr[r, k]); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
        img = np.array(synth.render(items[k]["objs"]))
        if r == 0:
            ax.imshow(img)
            if k == 0: ax.set_title(f"(c) [CLS] attention of the top binding head (L{l+1}, H{h+1})", loc="left", fontsize=6.8)
        else:
            a = A[l][k, h].reshape(7, 7); a = a / a.max()
            m = np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((224, 224), Image.NEAREST)) / 255.
            ax.imshow(img); ax.imshow(m, cmap="magma", alpha=0.7)
save(fig, "fig_image_internals")
print("top head", l + 1, h + 1, "mean ratio", ratio.mean(), "energy-weighted", (H["bind_energy"] * ratio).sum() / H["bind_energy"].sum())
