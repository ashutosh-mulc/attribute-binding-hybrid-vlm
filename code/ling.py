"""Linguistic annotation of swap items + parser-generated swaps for COCO fit captions."""
import json, re, difflib, random, sys
import numpy as np
import spacy
NLP = spacy.load("/home/claude/bind/data/whl/en_core_web_sm/en_core_web_sm-3.7.1")
D = "/home/claude/bind/data"

COLORS = set("red orange yellow green blue purple pink brown black white gray grey silver gold tan beige maroon navy".split())


def adj_class(w):
    w = w.lower()
    if w in COLORS: return "color"
    if w in set("wooden metal plastic glass stone brick leather wood steel paper concrete ceramic marble".split()): return "material"
    if w in set("large small big little tall short long huge tiny giant wide narrow".split()): return "size"
    if w in set("old young new adult baby".split()): return "age"
    return "other"


def swap_features(pos, neg):
    """Locate swapped tokens and describe their syntax in the positive caption."""
    dp = NLP(pos)
    pw = [t.text.lower() for t in dp]
    nw = [t.text.lower() for t in NLP.tokenizer(neg)]
    f = {"n_tok": len(pw)}
    if len(pw) != len(nw):
        f["kind"] = "complex"; return f
    diff = [k for k in range(len(pw)) if pw[k] != nw[k]]
    if len(diff) != 2 or not (pw[diff[0]] == nw[diff[1]] and pw[diff[1]] == nw[diff[0]]):
        f["kind"] = "complex"; f["n_diff"] = len(diff); return f
    toks = [dp[k] for k in diff]
    f["kind"] = "swap2"
    f["deps"] = [t.dep_ for t in toks]; f["pos"] = [t.pos_ for t in toks]
    f["words"] = [t.text for t in toks]
    f["heads"] = [t.head.text for t in toks]
    f["dep_dist"] = [abs(t.i - t.head.i) for t in toks]
    f["prenominal"] = [bool(t.dep_ in ("amod", "compound", "nummod") and t.i < t.head.i) for t in toks]
    f["from_end"] = [len(pw) - t.i for t in toks]
    f["gap"] = abs(toks[0].i - toks[1].i)
    f["classes"] = [adj_class(t.text) for t in toks]
    if all(f["prenominal"]):
        f["frame"] = "attributive"
    elif any(t.dep_ in ("acomp", "attr", "oprd") for t in toks):
        f["frame"] = "predicative"
    else:
        f["frame"] = "other"
    return f


def frame_of(sent):
    """Coarse construction of a (paraphrased) caption: does it contain predicative adjectives?"""
    d = NLP(sent)
    deps = [t.dep_ for t in d if t.pos_ == "ADJ"]
    if any(x in ("acomp", "attr", "oprd") for x in deps): return "predicative"
    if any(x == "amod" for x in deps): return "attributive"
    return "none"


def coco_swaps(caps, rng):
    """For each caption with >=2 amod adjectives on different nouns: swap them; also make a
    replace-attribute negative (same class adjective)."""
    out = []
    by_class = {}
    for c in caps:
        for t in NLP(c):
            if t.dep_ == "amod":
                by_class.setdefault(adj_class(t.text), set()).add(t.text.lower())
    by_class = {k: sorted(v) for k, v in by_class.items()}
    for c in caps:
        d = NLP(c)
        am = [t for t in d if t.dep_ == "amod" and t.head.pos_ in ("NOUN", "PROPN")]
        words = [t.text_with_ws for t in d]
        rec = {"caption": c}
        pairs = [(a, b) for i, a in enumerate(am) for b in am[i + 1:] if a.head.i != b.head.i and a.text.lower() != b.text.lower()]
        if pairs:
            a, b = pairs[rng.randint(len(pairs))]
            w = list(words)
            w[a.i] = b.text + a.whitespace_; w[b.i] = a.text + b.whitespace_
            rec["swap"] = "".join(w)
        if am:
            a = am[rng.randint(len(am))]
            pool = [x for x in by_class.get(adj_class(a.text), []) if x != a.text.lower()]
            if pool:
                w = list(words); w[a.i] = pool[rng.randint(len(pool))] + a.whitespace_
                rec["replace"] = "".join(w)
        nouns = [t for t in d if t.pos_ == "NOUN"]
        if len(nouns) >= 2:
            x, y = rng.choice(len(nouns), 2, replace=False); x, y = nouns[x], nouns[y]
            if x.text.lower() != y.text.lower():
                w = list(words); w[x.i] = y.text + x.whitespace_; w[y.i] = x.text + y.whitespace_
                rec["swap_obj"] = "".join(w)
        out.append(rec)
    return out


if __name__ == "__main__":
    ann = {}
    sw = json.load(open(f"{D}/sugarcrepe/swap_att.json"))
    ann["swap_att"] = {k: swap_features(v["caption"], v["negative_caption"]) for k, v in sw.items()}
    pp = json.load(open(f"{D}/hf/SugarCrepe_pp/data/swap_att.json"))
    ann["scpp_swap_att_frames"] = {str(r["id"]): {"cap1": frame_of(r["caption"]), "cap2": frame_of(r["caption2"])} for r in pp}
    ra = json.load(open(f"{D}/sugarcrepe/replace_att.json"))
    ann["replace_att"] = {k: {"n_tok": len(v["caption"].split())} for k, v in ra.items()}
    json.dump(ann, open(f"{D}/ling_ann.json", "w"))
    from collections import Counter
    print(Counter(a["kind"] for a in ann["swap_att"].values()), Counter(a.get("frame") for a in ann["swap_att"].values()))
    print(Counter((a["cap1"], a["cap2"]) for a in ann["scpp_swap_att_frames"].values()).most_common(6))
    # COCO fit captions
    sc_files = set()
    import glob
    for f in glob.glob(f"{D}/sugarcrepe/*.json"):
        sc_files |= {v["filename"] for v in json.load(open(f)).values()}
    coco = json.load(open(f"{D}/annotations/captions_val2017.json"))
    id2f = {im["id"]: im["file_name"] for im in coco["images"]}
    caps = {}
    for a in coco["annotations"]:
        fn = id2f[a["image_id"]]
        if fn in sc_files: continue
        caps.setdefault(fn, []).append(a["caption"].strip())
    rng = np.random.RandomState(0)
    fit = []
    for fn in sorted(caps):
        for r in coco_swaps(caps[fn], rng):
            r["filename"] = fn; fit.append(r)
    json.dump(fit, open(f"{D}/coco_fit.json", "w"))
    print("fit images", len(caps), "captions", len(fit), "with swap", sum("swap" in r for r in fit),
          "with replace", sum("replace" in r for r in fit), "with swap_obj", sum("swap_obj" in r for r in fit))
    for r in fit[:40]:
        if "swap" in r: print(r["caption"], "||", r["swap"])
