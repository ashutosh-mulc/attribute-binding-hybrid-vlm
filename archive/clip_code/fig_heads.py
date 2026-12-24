import numpy as np, json
from figstyle import *
setup()
Mc = json.load(open("/home/claude/bind/results/mech_text_clip-b32.json"))
Ms = json.load(open("/home/claude/bind/results/mech_text_siglip-b16.json"))
pair = json.load(open("/home/claude/bind/results/single_head_siglip-b16pair.json"))
fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 1.75), gridspec_kw={"width_ratios": [1, 1, 1.1, 1.1], "wspace": 0.75})
for ax, M, t in [(axs[0], Mc, "(a) CLIP B/32"), (axs[1], Ms, "(b) SigLIP B/16")]:
    A = np.array(M["dep_attn"]["d2"])
    im = ax.imshow(A.T, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=0.15)
    ax.set_title(t + r": noun$\to$adj., $d\geq2$", loc="left", fontsize=6.2); ax.set_xlabel("layer"); ax.grid(False)
    L, H = A.shape
    ax.set_xticks([0, L // 2, L - 1]); ax.set_xticklabels([1, L // 2 + 1, L]); ax.set_yticks([0, H - 1]); ax.set_yticklabels([1, H])
axs[0].set_ylabel("head")
cb = fig.colorbar(im, ax=axs[1], fraction=0.06, pad=0.04); cb.ax.tick_params(labelsize=5)
for ax, M, t, extra in [(axs[2], Mc, "(c) knock-out, CLIP B/32", None), (axs[3], Ms, "(d) knock-out, SigLIP B/16", pair)]:
    ab = M["ablation"]; ks = [4, 8, 16]; x = np.arange(3)
    ax.bar(x - 0.19, [ab[f"top{k}"]["probe_final"] for k in ks], 0.36, color=C1, label="top dep. heads")
    ax.bar(x + 0.19, [ab[f"rand{k}"]["probe_final"] for k in ks], 0.36, yerr=[ab[f"rand{k}_std"]["probe_final"] for k in ks], color=GRAY, label="random heads", error_kw={"lw": 0.7, "capsize": 1.5})
    ax.axhline(ab["top0"]["probe_final"], color=DARK, ls="--", lw=0.7, label="intact")
    labs = [f"{k}" for k in ks]
    if extra:
        v = list(extra.values())[0]["probe"]; ax.bar(3, v, 0.5, color=C2, label=None)
        labs.append("pair")
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs); ax.set_xlabel("heads knocked out"); ax.set_ylim(0.5, 1.0)
    ax.set_title(t, loc="left", fontsize=6.2)
axs[2].set_ylabel("S-probe accuracy"); axs[2].legend(fontsize=5, loc="lower left")
save(fig, "fig_heads")
