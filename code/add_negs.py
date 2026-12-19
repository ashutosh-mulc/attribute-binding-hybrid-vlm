"""Add parser-generated 'add-attribute' negatives to the COCO fit set: insert an adjective (not in the caption)
before a bare noun. Patches coco_fit.json and (if given) an existing embedding cache."""
import json, sys, numpy as np
import ling
D = "/home/claude/bind/data"
fit = json.load(open(f"{D}/coco_fit.json"))
rng = np.random.RandomState(1)
vocab = {}
for r in fit:
    for t in ling.NLP(r["caption"]):
        if t.dep_ == "amod": vocab[t.text.lower()] = vocab.get(t.text.lower(), 0) + 1
vocab = [w for w, c in sorted(vocab.items(), key=lambda x: -x[1]) if c >= 5]
for r in fit:
    if "add" in r or not ("swap" in r or "replace" in r): continue
    d = ling.NLP(r["caption"])
    bare = [t for t in d if t.pos_ == "NOUN" and not any(c.dep_ == "amod" for c in t.children)]
    if not bare: continue
    n = bare[rng.randint(len(bare))]
    present = {t.text.lower() for t in d}
    adj = [w for w in vocab if w not in present]
    w = [t.text_with_ws for t in d]
    w[n.i] = adj[rng.randint(min(60, len(adj)))] + " " + w[n.i]
    r["add"] = "".join(w)
json.dump(fit, open(f"{D}/coco_fit.json", "w"))
print("add negatives", sum("add" in r for r in fit), [r["add"] for r in fit if "add" in r][:5])
