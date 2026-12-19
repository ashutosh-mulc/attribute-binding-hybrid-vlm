import numpy as np, json
from figstyle import *
setup()
R = json.load(open("/home/claude/bind/results/frame_transfer.json"))
short = ["pre", "rel", "pred", "part", "with"]
fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 1.55), gridspec_kw={"wspace": 0.34})
for k, (m, what, t) in enumerate([("clip-b32", "text_cos", "CLIP B/32: cos($\\Delta_T^a,\\Delta_T^b$)"), ("siglip-b16", "text_cos", "SigLIP B/16: cos($\\Delta_T^a,\\Delta_T^b$)"),
                                  ("clip-b32", "transfer_acc", "CLIP B/32: read-out transfer"), ("siglip-b16", "transfer_acc", "SigLIP B/16: read-out transfer")]):
    ax = axs[k]; A = np.array(R[m][what])
    vmin, vmax = (0, 1) if what == "text_cos" else (0.3, 1.0)
    im = ax.imshow(A, cmap="Blues" if what == "text_cos" else "Oranges", vmin=vmin, vmax=vmax)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{A[i,j]:.2f}"[1:] if A[i, j] < 1 else "1", ha="center", va="center", fontsize=5.2, color="white" if A[i, j] > (0.65 if what == "text_cos" else 0.8) else DARK)
    ax.set_xticks(range(5)); ax.set_xticklabels(short, fontsize=5.6); ax.set_yticks(range(5)); ax.set_yticklabels(short if k in (0, 2) else [], fontsize=5.6)
    ax.set_title(f"({'abcd'[k]}) " + t, loc="left", fontsize=6.1); ax.grid(False)
    if what == "transfer_acc": ax.set_xlabel("test frame", fontsize=6); 
    if k == 2: ax.set_ylabel("fit frame", fontsize=6)
save(fig, "fig_frames")
