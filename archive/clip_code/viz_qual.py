"""Qualitative internals for CLIP B/32: MaskCLIP-style phrase maps on synthetic + COCO images.
Saves arrays to cache/qual_maps.npz for plotting."""
import numpy as np, torch, json
from PIL import Image
import lib, synth
de = lib.DualEncoder("clip-b32")
vm = de.m.vision_model

def maskclip(pix):
    rec = {"resid": True}
    de.encode_image(pix=pix, rec=rec)
    xprev = rec["X"][-2]  # input to last layer
    L = de.V.layers[-1]
    v = L.self_attn.v_proj(L.layer_norm1(xprev))
    o = L.self_attn.out_proj(v)
    p = de.m.visual_projection(vm.post_layernorm(o[:, 1:]))
    return lib.nrm(p)

scenes = [
    [["red", "square", 60, 112, 36], ["blue", "circle", 164, 112, 36]],
    [["yellow", "triangle", 60, 60, 32], ["green", "star", 164, 164, 36]],
]
ims = [synth.render(s) for s in scenes]
coco = Image.open("/home/claude/bind/data/val2017/000000565045.jpg").convert("RGB")
ims.append(coco)
pix = de.preprocess(ims)
P = maskclip(pix)  # B, 49, 512
phr = {0: ["red", "square", "a red square", "a blue square"],
       1: ["yellow", "star", "a yellow star", "a green star"],
       2: ["blue", "towels", "blue towels", "white towels"]}
out = {}
for b, ps in phr.items():
    T = lib.nrm(de.encode_text([f"a photo of {p}." if len(p.split()) == 1 else f"a photo of {p}." for p in ps]))
    S = (P[b] @ T.T).numpy()  # 49 x nphr
    g = int(np.sqrt(S.shape[0]))
    out[f"maps_{b}"] = S.T.reshape(len(ps), g, g)
    # pooled scores for the same phrases
    I = lib.nrm(de.encode_image(pix=pix[b:b + 1]))
    out[f"pooled_{b}"] = (I @ T.T).numpy()[0]
for b, im in enumerate(ims):
    out[f"img_{b}"] = np.array(im.resize((224, 224)))
np.savez_compressed("/home/claude/bind/cache/qual_maps.npz", **out)
json.dump(phr, open("/home/claude/bind/cache/qual_phr.json", "w"))
for b in phr: print(phr[b], np.round(out[f"pooled_{b}"], 4))
