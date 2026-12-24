import numpy as np, json
from figstyle import *
setup()
R = json.load(open("/home/claude/bind/results/g0_clip-b32.json"))
fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.45), gridspec_kw={"wspace": 0.5})
for ax, k, t in [(axs[0], "proj_text", r"(a) $W_T$ (text head)"), (axs[1], "proj_image", r"(b) $W_I$ (image head)")]:
    P = R[k]; sv = np.array(P["sv"]); eb = np.cumsum(P["energy_binding"]); ec = np.cumsum(P["energy_concept"])
    x = np.arange(1, len(sv) + 1)
    ax.plot(x, eb, color=C1, label="binding diff.")
    ax.plot(x, ec, color=C2, label="concept diff.")
    ax.plot(x, np.cumsum(sv ** 2) / np.sum(sv ** 2), color=GRAY, ls=":", label=r"$\sigma^2$ of head")
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlabel("singular direction (sorted)")
    ax.set_title(t + f"\ngain b/c = {P['gain_binding']:.2f}/{P['gain_concept']:.2f}", loc="left", fontsize=6.4)
axs[0].set_ylabel("cumulative energy"); axs[0].legend(fontsize=5.2, loc="upper left")
save(fig, "fig_weights")
