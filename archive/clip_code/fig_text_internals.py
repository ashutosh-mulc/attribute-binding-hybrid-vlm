import numpy as np, json, os
from figstyle import *
setup()
M = json.load(open("/home/claude/bind/results/mech_text_clip-b32.json"))
P = json.load(open("/home/claude/bind/results/patch_clip-b32.json"))
fig = plt.figure(figsize=(FULL_W, 2.05))
gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.05, 1.35], wspace=0.38)
ax = fig.add_subplot(gs[0])
cols = {"prenominal": C1, "relative": C2, "predicative": C3, "participle": C4}
lab = {"prenominal": "a red square", "relative": "a square that is red", "predicative": "the square is red", "participle": "a square colored red"}
for f, c in cols.items():
    v = M["layer_swapdist"][f]; ax.plot(range(1, len(v) + 1), v, color=c, marker="o", ms=2.5, label=lab[f])
ax.set_xlabel("text layer"); ax.set_ylabel(r"$\|h^{+}-h^{-}\| / \|h^{+}\|$ at pooled token")
ax.set_title("(a) swap salience across layers", loc="left"); ax.legend(fontsize=5.6, loc="upper left")
ax.set_xticks([1, 4, 8, 12])
def clean(t): return t.replace("</w>", "").replace("<|startoftext|>", "[SOS]").replace("<|endoftext|>", "[EOS]")
for k, (f, title) in enumerate([("prenominal", "(b) patching, prenominal"), ("relative", "(c) patching, relative clause")]):
    ax = fig.add_subplot(gs[k + 1])
    E = np.array(P[f]["eff"])[1:]  # layers 0..L-1 outputs (drop embedding row for compactness)
    toks = [clean(t) for t in P[f]["tokens"]]
    E = E[:, 1:]; toks = toks[1:]
    vmax = 1.0
    im = ax.imshow(E, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
    ax.set_xticks(range(len(toks))); ax.set_xticklabels(toks, rotation=60, fontsize=5.6, ha="right")
    ax.set_yticks([0, 3, 7, 11]); ax.set_yticklabels([1, 4, 8, 12]); ax.set_ylabel("layer"); ax.grid(False)
    ax.set_title(title, loc="left")
    for i in range(E.shape[0]):
        for j in range(E.shape[1]):
            if abs(E[i, j]) > 1.0: ax.text(j, i, f"{E[i,j]:.1f}", ha="center", va="center", fontsize=3.8, color="white")
cb = fig.colorbar(im, ax=fig.axes[1:], fraction=0.025, pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.set_label("swap effect recovered", fontsize=5.8)
save(fig, "fig_text_internals")
