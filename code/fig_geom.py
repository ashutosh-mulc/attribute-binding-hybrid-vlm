import numpy as np, json, os
from figstyle import *
setup()
avail = [m for m in MODELS if os.path.exists(f"/home/claude/bind/results/g0_{m}.json") and "twin_text" in json.load(open(f"/home/claude/bind/results/g0_{m}.json"))]
G = {m: json.load(open(f"/home/claude/bind/results/g0_{m}.json")) for m in avail}
fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 1.75), gridspec_kw={"width_ratios": [1, 1.5, 1.15], "wspace": 0.42})
# (a) principal-angle cosines, k=8
ax = axs[0]
rng = np.random.RandomState(0)
for m, ls in [("clip-b32", "-"), ("siglip-b16", "--")]:
    if m not in G: continue
    g = G[m]["geometry"]["prenominal"]
    ax.plot(range(1, 9), g["cos_concept_k8"], ls, color=C2, marker="o", label="concept" if ls == "-" else None)
    ax.plot(range(1, 9), g["cos_binding_k8"], ls, color=C1, marker="s", label="binding" if ls == "-" else None)
d = 512; rs = []
for _ in range(50):
    A = np.linalg.qr(rng.randn(d, 8))[0]; B = np.linalg.qr(rng.randn(d, 8))[0]; rs.append(np.linalg.svd(A.T @ B, compute_uv=False))
ax.plot(range(1, 9), np.mean(rs, 0), ":", color=GRAY, label="random")
ax.set_xticks([1, 2, 4, 6, 8])
ax.set_xlabel("principal angle index j"); ax.set_ylabel(r"cos $\theta_j$ (image vs text)"); ax.set_ylim(0, 1)
ax.set_title("(a) principal angles, k = 8", loc="left")
ax.legend(loc="upper right", handlelength=1.6, fontsize=5.8)
ax.text(0.03, 0.03, "solid: CLIP B/32\ndashed: SigLIP B/16", transform=ax.transAxes, fontsize=5.4, color=DARK)
# (b) matched-pair cosine of difference vectors per model
ax = axs[1]
x = np.arange(len(avail)); w = 0.36
pb = [G[m]["geometry"]["prenominal"]["pair_cos_binding"] for m in avail]
pc = [G[m]["geometry"]["prenominal"]["pair_cos_concept"] for m in avail]
ax.bar(x - w / 2 - 0.01, pc, w, color=C2, label="concept")
ax.bar(x + w / 2 + 0.01, pb, w, color=C1, label="binding")
ax.set_xticks(x); ax.set_xticklabels([MODEL_NAMES[m].replace(" ", "\n") for m in avail], fontsize=5.8)
ax.set_ylabel("mean matched-pair cosine"); ax.set_ylim(0, 0.8); ax.axhline(0, color=DARK, lw=0.6)
ax.set_title("(b) cos(image diff., text diff.), matched pairs", loc="left"); ax.legend(loc="upper right", ncol=2, fontsize=5.8, bbox_to_anchor=(1.0, 1.04))
for i, v in enumerate(pb): ax.text(i + w / 2 + 0.01, v + 0.012, f"{v:.2f}", ha="center", fontsize=5.2)
# (c) energy vs alignment decomposition (B/32): norm of difference and alignment
ax = axs[2]
m = "clip-b32"; R = G[m]
fr = ["prenominal", "relative", "predicative", "participle", "with"]
eT = [R["xmodal"][f]["dT_norm"] for f in fr]; gT = [R["xmodal"][f]["gT_norm"] for f in fr]
ax.bar(np.arange(5) - 0.19, gT, 0.36, color=C2, label=r"concept $\|\Gamma_T\|$")
ax.bar(np.arange(5) + 0.19, eT, 0.36, color=C1, label=r"binding $\|\Delta_T\|$")
ax.axhline(R["dI_norm"], color=C3, lw=1.1, ls="--", label=r"image $\|\Delta_I\|$")
ax.set_xticks(range(5)); ax.set_xticklabels(["pre-\nnominal", "relative", "predic-\native", "parti-\nciple", "with-\nPP"], fontsize=5.8)
ax.set_ylabel("difference norm"); ax.set_title("(c) salience by frame (CLIP B/32)", loc="left")
ax.set_ylim(0, 0.72); ax.legend(loc="upper right", fontsize=5.6, ncol=1, bbox_to_anchor=(1.02, 1.04))
save(fig, "fig_geometry")
print(avail)
