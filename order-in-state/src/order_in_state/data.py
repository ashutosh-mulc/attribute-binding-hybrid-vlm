"""Every stimulus is generated here from a seed. Nothing is downloaded."""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RGB = dict(red=(214, 39, 40), blue=(31, 90, 200), green=(40, 160, 60), yellow=(245, 205, 40), purple=(140, 60, 170), black=(25, 25, 25))
SHAPES = ["circle", "square", "triangle", "star", "diamond", "cross"]
COLOUR = dict(
    en=dict(red="red", blue="blue", green="green", yellow="yellow", purple="purple", black="black"),
    hi=dict(red="लाल", blue="नीला", green="हरा", yellow="पीला", purple="बैंगनी", black="काला"),
    zh=dict(red="红色", blue="蓝色", green="绿色", yellow="黄色", purple="紫色", black="黑色"),
    es=dict(red="rojo", blue="azul", green="verde", yellow="amarillo", purple="morado", black="negro"),
    de=dict(red="rot", blue="blau", green="grün", yellow="gelb", purple="lila", black="schwarz"),
)
OPTIONS = dict(
    en="Options: {0} or {1}. Answer with one word.", hi="विकल्प: {0} या {1}। एक शब्द में उत्तर दें।", zh="选项：{0}或{1}。只回答一个词。",
    es="Opciones: {0} o {1}. Responde con una palabra.", de="Optionen: {0} oder {1}. Antworte mit einem Wort.",
)
# word -> (family, position it picks out in two images, question). -1 = the last image.
WORDS = {
    "en": {
        "first": ("primacy", 0, "What colour is the shape in the first image?"),
        "earliest": ("primacy", 0, "What colour is the shape in the earliest image?"),
        "earlier": ("primacy", 0, "What colour is the shape in the earlier image?"),
        "former": ("primacy", 0, "Of the two images, what colour is the shape in the former?"),
        "last": ("recency", -1, "What colour is the shape in the last image?"),
        "most recent": ("recency", -1, "What colour is the shape in the most recent image?"),
        "later": ("recency", -1, "What colour is the shape in the later image?"),
        "latter": ("recency", -1, "Of the two images, what colour is the shape in the latter?"),
    },
    "hi": {"first": ("primacy", 0, "पहली तस्वीर में आकृति का रंग क्या है?"), "last": ("recency", -1, "आख़िरी तस्वीर में आकृति का रंग क्या है?")},
    "zh": {"first": ("primacy", 0, "第一张图片中的形状是什么颜色？"), "last": ("recency", -1, "最后一张图片中的形状是什么颜色？")},
    "es": {"first": ("primacy", 0, "¿De qué color es la figura de la primera imagen?"), "last": ("recency", -1, "¿De qué color es la figura de la última imagen?")},
    "de": {"first": ("primacy", 0, "Welche Farbe hat die Form im ersten Bild?"), "last": ("recency", -1, "Welche Farbe hat die Form im letzten Bild?")},
}
RANK3 = {"first": 0, "second": 1, "third": 2, "last": 2}
EVENTS = [  # (noun, clause)
    ("bell", "the bell rang"), ("light", "the light flashed"), ("door", "the door opened"), ("phone", "the phone buzzed"),
    ("dog", "the dog barked"), ("baby", "the baby cried"), ("car", "the car stopped"), ("window", "the window broke"),
    ("train", "the train arrived"), ("lamp", "the lamp fell"), ("clock", "the clock chimed"), ("rain", "the rain started"),
]
# {e} = the event that happened first, {l} = the later one. iconic = mentioned in the order they happened.
CLAUSES = {
    "iconic before": (True, "{e}", " before {l}."),
    "iconic after": (True, "After {e},", " {l}."),
    "non-iconic before": (False, "Before {l},", " {e}."),
    "non-iconic after": (False, "{l}", " after {e}."),
}


@dataclass
class Item:
    id: str
    cluster: str                 # unit of resampling: the unordered pair of contents
    question: str
    answers: tuple[str, str]     # (correct, other)
    images: list = field(default_factory=list)
    segments: list[str] = field(default_factory=list)   # text experiments: the clauses or passages
    meta: dict = field(default_factory=dict)
    cut: int | None = None       # passages: number of tokens kept of each
    twin: str | None = None      # id of the same question with the two images in the other order


SIZE = 256      # pixels per side; one token covers 32 x 32


def draw(colour: str, shape: str, seed: int) -> Image.Image:
    size = SIZE
    r = random.Random(f"{colour}-{shape}-{seed}")
    im = Image.new("RGB", (size, size), (236, 236, 232))
    d, R = ImageDraw.Draw(im), size * r.uniform(0.24, 0.32)
    x, y = (size / 2 + r.uniform(-0.12, 0.12) * size for _ in range(2))
    ring = lambda n, rad, off=-math.pi / 2: [(x + rad(i) * math.cos(off + 2 * math.pi * i / n), y + rad(i) * math.sin(off + 2 * math.pi * i / n)) for i in range(n)]
    c = RGB[colour]
    if shape == "circle":
        d.ellipse([x - R, y - R, x + R, y + R], fill=c)
    elif shape == "square":
        d.rectangle([x - 0.85 * R, y - 0.85 * R, x + 0.85 * R, y + 0.85 * R], fill=c)
    elif shape == "cross":
        w = 0.33 * R
        d.rectangle([x - R, y - w, x + R, y + w], fill=c), d.rectangle([x - w, y - R, x + w, y + R], fill=c)
    else:
        n, rad = {"triangle": (3, lambda i: 1.1 * R), "diamond": (4, lambda i: R * (1.1 if i % 2 == 0 else 0.75)), "star": (10, lambda i: R * (1.15 if i % 2 == 0 else 0.48))}[shape]
        d.polygon(ring(n, rad), fill=c)
    return im


def _folder_pool(folder):
    """Your own photos: <folder>/<label>__anything.jpg, one-word labels. They replace the drawn shapes."""
    pool = {}
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and "__" in p.name:
            pool.setdefault(p.name.split("__")[0], []).append(p)
    if len(pool) < 4:
        raise SystemExit(f"{folder}: need at least 4 labels, named like dog__001.jpg")
    return pool


def _pairs(n_pairs, seed, folder=None):
    r = random.Random(seed)
    if folder:
        pool = _folder_pool(folder)
        combos = list(itertools.combinations(sorted(pool), 2)); r.shuffle(combos)
        for i in range(n_pairs):
            a, b = combos[i % len(combos)]
            load = lambda w: Image.open(r.choice(pool[w])).convert("RGB").resize((SIZE, SIZE))
            yield f"{a}|{b}|{i // len(combos)}", [dict(key=w, colour=w, shape=None, image=load(w)) for w in (a, b)]
        return
    combos = [((c1, s1), (c2, s2)) for c1, c2 in itertools.combinations(RGB, 2) for s1, s2 in itertools.permutations(SHAPES, 2)]
    r.shuffle(combos)
    for i in range(n_pairs):
        k = i // len(combos)
        yield "|".join("-".join(x) for x in combos[i % len(combos)]) + f"|{k}", [
            dict(key=f"{c}-{s}", colour=c, shape=s, image=draw(c, s, seed + k)) for c, s in combos[i % len(combos)]]


def image_items(n_pairs: int, seed: int = 0, langs=("en",), words=None, folder=None, content=True) -> list[Item]:
    """Two images, both orders, both option orders. `content` adds the order-free control question."""
    out = []
    for pid, (A, B) in _pairs(n_pairs, seed, folder):
        for lang in langs:
            qs = [(w, *spec) for w, spec in WORDS[lang].items() if words is None or w in words]
            name = (lambda x: COLOUR[lang][x["colour"]]) if not folder else (lambda x: x["colour"])
            for flip, order in enumerate(((A, B), (B, A))):
                for swap in (0, 1):
                    opts = [name(A), name(B)][:: -1 if swap else 1]
                    def add(w, fam, q, right, other):
                        if folder:
                            q = q.replace("What colour is the shape in", "What is shown in").replace("what colour is the shape in", "what is shown in")
                        out.append(Item(f"{pid}/{lang}/{w}/{flip}{swap}", pid, q + " " + OPTIONS[lang].format(*opts), (name(right), name(other)),
                                        [x["image"] for x in order], meta=dict(lang=lang, word=w, family=fam, flip=flip, swap=swap),
                                        twin=f"{pid}/{lang}/{w}/{1 - flip}{swap}"))
                    for w, fam, pos, q in qs:
                        add(w, fam, q, order[pos], order[1 - (pos % 2)])
                    if content and lang == "en" and not folder:
                        for pos in (0, 1):   # which image holds the answer; the question itself never mentions order
                            add(f"content{pos}", "content", f"What colour is the {order[pos]['shape']}?", order[pos], order[1 - pos])
    return out


def rank_items(n_sets: int, seed: int = 0) -> list[Item]:
    """Three images. 'second' is the case that old-versus-new alone cannot settle."""
    r, out = random.Random(seed + 7), []
    for i in range(n_sets):
        cs, ss = r.sample(list(RGB), 3), r.sample(SHAPES, 3)
        for rot in range(3):
            order = [(cs[(j + rot) % 3], ss[(j + rot) % 3]) for j in range(3)]
            for w, pos in RANK3.items():
                for foil in [j for j in range(3) if j != pos]:
                    opts = [order[pos][0], order[foil][0]]
                    if (rot + foil) % 2:
                        opts.reverse()
                    out.append(Item(f"set{i}/{rot}/{w}/{foil}", f"set{i}", f"What colour is the shape in the {w} image? " + OPTIONS["en"].format(*opts),
                                    (order[pos][0], order[foil][0]), [draw(c, s, seed) for c, s in order],
                                    meta=dict(lang="en", word=w, family="rank", foil=foil, dist=abs(foil - pos))))
    return out


ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth".split()


def draw_letter(ch: str, colour: str) -> Image.Image:
    im = Image.new("RGB", (SIZE, SIZE), (236, 236, 232))
    ImageDraw.Draw(im).text((SIZE / 2, SIZE / 2), ch, fill=RGB[colour], font=ImageFont.load_default(int(SIZE * 0.7)), anchor="mm")
    return im


def list_items(n_sets: int, seed: int = 0, lengths=(4, 8, 16)) -> list[Item]:
    """Long lists of coloured letters for the repair experiment; the wrong option is always a neighbour.
    Half the sets tune the repair, the other half test it. Every question is also asked with written
    labels ("Image 1:", ...), the cheap alternative the repair has to beat."""
    r, out = random.Random(seed + 13), []
    for i in range(n_sets):
        for N in lengths:
            ch = r.sample("ABCDEFGHJKLMNPRSTUVWXYZ", N)
            cs = [r.choice(list(RGB))]
            while len(cs) < N:
                cs.append(r.choice([c for c in RGB if c != cs[-1]]))         # neighbours differ in colour
            ims = [draw_letter(x, c) for x, c in zip(ch, cs)]
            for pos in sorted({0, 1, N // 2, N - 2, N - 1}):
                foil = r.choice([j for j in (pos - 1, pos + 1) if 0 <= j < N])
                ask = dict(order=(f"Which letter is in the {ORDINALS[pos]} image?", ch), content=(f"What colour is the letter {ch[pos]}?", cs))
                for kind, (q, val) in ask.items():
                    opts = [val[pos], val[foil]]
                    if r.random() < 0.5:
                        opts.reverse()
                    for lab in (False, True):
                        out.append(Item(f"list{i}/{N}/{pos}/{kind}/{int(lab)}", f"list{i}", q + " " + OPTIONS["en"].format(*opts), (val[pos], val[foil]), ims,
                                        meta=dict(kind=kind, n_images=N, pos=pos, labelled=lab, split="tune" if i % 2 == 0 else "test")))
    return out


def clause_items(n_pairs: int, seed: int = 0) -> list[Item]:
    """before/after sentences where order of mention and order of events agree (iconic) or not."""
    pairs = list(itertools.permutations(EVENTS, 2)); random.Random(seed).shuffle(pairs)
    out = []
    for e, l in pairs[:n_pairs]:
        for name, (iconic, c1, c2) in CLAUSES.items():
            seg = [c.format(e=e[1], l=l[1]) for c in (c1, c2)]
            seg[0] = seg[0][0].upper() + seg[0][1:]
            for w, (right, other) in dict(first=(e, l), last=(l, e)).items():
                for swap in (0, 1):
                    opts = [e[0], l[0]][:: -1 if swap else 1]
                    out.append(Item(f"{e[0]}|{l[0]}/{name}/{w}/{swap}", "|".join(sorted((e[0], l[0]))),
                                    f" Which happened {w}, the {opts[0]} or the {opts[1]}? Answer with one word.", (right[0], other[0]),
                                    segments=seg, meta=dict(lang="en", word=w, family="clause", clause=name, iconic=iconic, connective=name.split()[-1], swap=swap)))
    return out
