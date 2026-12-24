"""Embed all real benchmarks for one model. Usage: python embed_real.py MODEL [max_fit_images]"""
import sys, os, json, glob, io, time
import numpy as np, pandas as pd, torch
from PIL import Image
import lib
key = sys.argv[1]; MAXFIT = int(sys.argv[2]) if len(sys.argv) > 2 else 3440
D = "/home/claude/bind/data"; OUT = f"/home/claude/bind/cache/real_{key}.npz"
de = lib.DualEncoder(key)
t0 = time.time()
z = dict(np.load(OUT, allow_pickle=True)) if os.path.exists(OUT) else {}

def enc_imgs(paths_or_ims, bs=32):
    ys, pres = [], []
    for i in range(0, len(paths_or_ims), bs):
        chunk = [p if isinstance(p, Image.Image) else Image.open(p).convert("RGB") for p in paths_or_ims[i:i + bs]]
        y, pre = de.encode_image(chunk, return_pre=True)
        ys.append(lib.nrm(y).numpy().astype(np.float32)); pres.append(pre.numpy().astype(np.float16))
        if (i // bs) % 10 == 0: print(f"  img {i}/{len(paths_or_ims)} {time.time()-t0:.0f}s", flush=True)
    return np.concatenate(ys), np.concatenate(pres)

TXT_CACHE = {}
def enc_txt(texts):
    texts = list(texts)
    new = sorted({t for t in texts if t not in TXT_CACHE}, key=lambda t: len(t))
    for i in range(0, len(new), 256):
        chunk = new[i:i + 256]
        y, pre = de.encode_text(chunk, return_pre=True, bs=64)
        y = lib.nrm(y).numpy().astype(np.float32); pre = pre.numpy().astype(np.float16)
        for j, t in enumerate(chunk): TXT_CACHE[t] = (y[j], pre[j])
        if (i // 256) % 8 == 0: print(f"  txt {i}/{len(new)} {time.time()-t0:.0f}s", flush=True)
    return np.stack([TXT_CACHE[t][0] for t in texts]), np.stack([TXT_CACHE[t][1] for t in texts])

# ---- SugarCrepe images + texts
splits = ["add_att", "add_obj", "replace_att", "replace_obj", "replace_rel", "swap_att", "swap_obj"]
sc = {s: json.load(open(f"{D}/sugarcrepe/{s}.json")) for s in splits}
sc_files = sorted({v["filename"] for s in splits for v in sc[s].values()})
if "sc_img" not in z:
    z["sc_files"] = np.array(sc_files)
    z["sc_img"], z["sc_img_pre"] = enc_imgs([f"{D}/val2017/{f}" for f in sc_files])
    np.savez(OUT, **z)
for s in splits:
    if f"sc_{s}_pos" in z: continue
    vals = list(sc[s].values())
    z[f"sc_{s}_pos"], z[f"sc_{s}_pos_pre"] = enc_txt([v["caption"] for v in vals])
    z[f"sc_{s}_neg"], z[f"sc_{s}_neg_pre"] = enc_txt([v["negative_caption"] for v in vals])
# SugarCrepe++ paraphrases
for s in ["swap_att", "swap_obj", "replace_att", "replace_obj", "replace_rel"]:
    if f"scpp_{s}_cap2" in z: continue
    pp = json.load(open(f"{D}/hf/SugarCrepe_pp/data/{s}.json"))
    z[f"scpp_{s}_cap1"], _ = enc_txt([r["caption"] for r in pp])
    z[f"scpp_{s}_cap2"], _ = enc_txt([r["caption2"] for r in pp])
    z[f"scpp_{s}_neg"], _ = enc_txt([r["negative_caption"] for r in pp])
    z[f"scpp_{s}_files"] = np.array([r["filename"] for r in pp])
np.savez(OUT, **z); print("sugarcrepe done", time.time() - t0, flush=True)

# ---- ARO VG-Attribution subset (crop to union bbox, as in ARO)
if "aro_img" not in z:
    dfs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/hf/ARO-Visual-Attribution/data/*"))])
    sel = np.random.RandomState(0).choice(len(dfs), 2000, replace=False)
    ims, tc, fc, atts = [], [], [], []
    for j in sel:
        r = dfs.iloc[j]
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        b = r["bbox"]; x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        im = im.crop((x, y, x + w, y + h)) if w > 4 and h > 4 else im
        ims.append(im); tc.append(r["true_caption"]); fc.append(r["false_caption"]); atts.append(list(r["attributes"]))
    z["aro_img"], z["aro_img_pre"] = enc_imgs(ims)
    z["aro_pos"], z["aro_pos_pre"] = enc_txt(tc); z["aro_neg"], z["aro_neg_pre"] = enc_txt(fc)
    z["aro_meta"] = np.array(json.dumps({"true": tc, "false": fc, "attributes": atts}))
    np.savez(OUT, **z); print("aro done", time.time() - t0, flush=True)

# ---- COCO fit set (disjoint images)
if MAXFIT > 0 and ("fit_img" not in z or "fit_add" not in z):
    REUSE = "fit_img" in z
    fit = json.load(open(f"{D}/coco_fit.json"))
    files = sorted({r["filename"] for r in fit})
    # prioritise images that have an attribute swap caption
    has_swap = sorted({r["filename"] for r in fit if "swap" in r})
    rest = [f for f in files if f not in set(has_swap)]
    files = (has_swap + rest)[:MAXFIT]
    fs = set(files)
    fit = [r for r in fit if r["filename"] in fs and ("swap" in r or "replace" in r)]
    z["fit_files"] = np.array(files)
    if not REUSE:
        z["fit_img"], z["fit_img_pre"] = enc_imgs([f"{D}/val2017/{f}" for f in files])
    fidx = {f: i for i, f in enumerate(files)}
    z["fit_cap_img"] = np.array([fidx[r["filename"]] for r in fit])
    z["fit_cap"], z["fit_cap_pre"] = enc_txt([r["caption"] for r in fit])
    for kind in ["swap", "replace", "swap_obj", "add"]:
        m = np.array([kind in r for r in fit])
        z[f"fit_{kind}_mask"] = m
        e, p = enc_txt([r[kind] for r in fit if kind in r])
        E = np.zeros((len(fit), e.shape[1]), np.float32); P = np.zeros((len(fit), p.shape[1]), np.float16)
        E[m], P[m] = e, p
        z[f"fit_{kind}"], z[f"fit_{kind}_pre"] = E, P
    np.savez(OUT, **z); print("fit done", time.time() - t0, flush=True)
# ---- retrieval sanity set: COCO captions of SugarCrepe test images
if "ret_cap" not in z:
    coco = json.load(open(f"{D}/annotations/captions_val2017.json"))
    id2f = {im["id"]: im["file_name"] for im in coco["images"]}
    f2i = {f: i for i, f in enumerate(z["sc_files"])}
    caps, idx = [], []
    for a in coco["annotations"]:
        f = id2f[a["image_id"]]
        if f in f2i and idx.count(f2i[f]) < 2 if False else f in f2i:
            caps.append(a["caption"].strip()); idx.append(f2i[f])
    # keep 2 captions per image
    keep, seen = [], {}
    for j, i in enumerate(idx):
        if seen.get(i, 0) < 2: keep.append(j); seen[i] = seen.get(i, 0) + 1
    z["ret_cap"], _ = enc_txt([caps[j] for j in keep]); z["ret_idx"] = np.array([idx[j] for j in keep])
    np.savez(OUT, **z)
print("ALL DONE", key, time.time() - t0)
