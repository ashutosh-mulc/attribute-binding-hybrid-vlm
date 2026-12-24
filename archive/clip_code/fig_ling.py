import numpy as np, json, os
from figstyle import *
setup()
RES = "/home/claude/bind/results"; D = "/home/claude/bind/data"
B = {m: json.load(open(f"{RES}/battery_{m}.json")) for m in MODELS if os.path.exists(f"{RES}/battery_{m}.json")}
B = {m: v for m, v in B.items() if "info_probe" in v["pre_d1"] or True}
order = ["next_to", "pre_d1", "two_sentences", "mixed_pre_rel", "mixed_rel_pre", "predicative", "of_color", "relative", "possessive"]
lab = {"next_to": "a red square next to\na blue circle", "pre_d1": "a red square and\na blue circle", "two_sentences": "a red square.\na blue circle.",
       "mixed_pre_rel": "a red square and a\ncircle that is blue", "mixed_rel_pre": "a square that is red\nand a blue circle",
       "predicative": "the square is red\nand the circle is blue", "of_color": "a square of red\ncolor and ...",
       "relative": "a square that is red\nand a circle that is blue", "possessive": "the square's color\nis red and ..."}
fig = plt.figure(figsize=(FULL_W, 2.25))
gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 0.9, 1.0], wspace=0.42)
ax = fig.add_subplot(gs[0])
# normalise salience by the model's own prenominal value so models are comparable
vals = np.array([[B[m][f]["swap_dist"] / B[m]["pre_d1"]["swap_dist"] for f in order] for m in B])
y = np.arange(len(order))[::-1]
ax.barh(y, vals.mean(0), color=[C1 if f in ("next_to", "pre_d1", "two_sentences") else (C3 if f.startswith("mixed") else C2) for f in order], height=0.62)
for k in range(vals.shape[0]):
    ax.plot(vals[k], y, "o", ms=1.8, color=DARK, alpha=0.55)
ax.set_yticks(y); ax.set_yticklabels([lab[f] for f in order], fontsize=5.4, linespacing=0.95)
ax.axvline(1.0, color=GRAY, lw=0.6, ls=":")
ax.set_xlabel(r"swap salience $\|\Delta_T\|$ (relative to prenominal)")
ax.set_title(f"(a) construction battery ({len(B)} models)", loc="left")
ax.grid(axis="y", visible=False)
# (b) dependency distance
ax = fig.add_subplot(gs[1])
dd = ["pre_d1", "pre_d2", "pre_d3", "pre_d4"]
for k, m in enumerate(B):
    v = [B[m][f]["bind_probe"] for f in dd]
    ax.plot([1, 2, 3, 4], v, color=C2, lw=0.6, alpha=0.45)
mv = np.array([[B[m][f]["swap_dist"] / B[m]["pre_d1"]["swap_dist"] for f in dd] for m in B]).mean(0)
ax.plot([1, 2, 3, 4], mv, color=C1, marker="o", lw=1.6, label="salience (rel.)")
pb = np.array([[B[m][f]["bind_probe"] for f in dd] for m in B]).mean(0)
ax.plot([1, 2, 3, 4], pb, color=C2, marker="s", lw=1.4, label="S-probe (mean)")
ax.axhline(0.5, color=GRAY, ls=":", lw=0.6)
ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("adjective-noun distance"); ax.set_ylim(0.3, 1.05)
ax.set_title("(b) dependency distance", loc="left"); ax.legend(fontsize=5.5, loc="upper right")
# (c) salience without alignment: frozen cross-modal accuracy vs text salience, and with a linear map
ax = fig.add_subplot(gs[2])
xs, ys, xm, ym = [], [], [], []
for m in MODELS:
    p = f"{RES}/g0_{m}.json"
    if not os.path.exists(p): continue
    g = json.load(open(p))
    for fr, v in g["xmodal"].items():
        xs.append(v["dT_norm"]); ys.append(v["swap_text"])
    lm = f"{RES}/linmap_{m}.json"
    if os.path.exists(lm):
        L = json.load(open(lm))
        for fr in L:
            xm.append(g["xmodal"][fr]["dT_norm"]); ym.append(L[fr]["random"]["binding_swap_acc"])
ax.scatter(xs, ys, s=9, color=GRAY, label="frozen cosine", zorder=3, edgecolor="white", linewidth=0.4)
ax.scatter(xm, ym, s=11, color=C1, marker="s", label="with linear map $M$", zorder=3, edgecolor="white", linewidth=0.4)
ax.axhline(0.5, color=GRAY, ls=":", lw=0.6)
ax.set_xlabel(r"text swap salience $\|\Delta_T\|$"); ax.set_ylabel("swap text-choice accuracy")
ax.set_ylim(0.4, 1.0); ax.legend(fontsize=5.5, loc="center right")
ax.set_title("(c) salience without alignment", loc="left")
save(fig, "fig_ling")

