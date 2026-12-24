"""Qwen3.5 harness: yes/no scoring, exact per-image visual features, channel captures, cache split.

Model: Qwen3.5 (early-fusion VLM). Text decoder layers follow config.text_config.layer_types:
"linear_attention" = Gated DeltaNet (GDN), "full_attention" = gated softmax attention (3:1 for 0.8B).

Score s(x, c) = logit("Yes") - logit("No") at the first answer position, thinking disabled
(VQAScore-style). Text attention runs eager (so probabilities are readable); vision attention runs sdpa
(a 1792-px image has 12,544 patches, too many for an eager attention matrix on a 16 GB GPU).
"""
import contextlib
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

T1 = 'Does this image show "{c}"? Please answer yes or no.'
T2 = 'Does the input show "{c}"? Please answer yes or no.'


class Harness:
    def __init__(self, name="Qwen/Qwen3.5-0.8B", dtype="float32", device="cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.name, self.device = name, device
        self.dtype = getattr(torch, dtype)
        self.proc = AutoProcessor.from_pretrained(name)
        if getattr(self.proc, "chat_template", None) is None:  # Base repos keep the template only in tokenizer_config
            self.proc.chat_template = self.proc.tokenizer.chat_template  # identical to the instruct template (E017)
        attn = {"": "sdpa", "text_config": "eager", "vision_config": "sdpa"}
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=self.dtype, attn_implementation=attn).to(device).eval()
        cfg = self.model.config
        self.cfg = cfg
        self.layer_types = list(cfg.text_config.layer_types)
        self.lm = self.model.model.language_model
        self.layers = self.lm.layers
        self.image_token_id = cfg.image_token_id
        self.vision_end_id = cfg.vision_end_token_id
        tok = self.proc.tokenizer
        self.yes = tok.encode("Yes", add_special_tokens=False)
        self.no = tok.encode("No", add_special_tokens=False)
        assert len(self.yes) == 1 and len(self.no) == 1, (self.yes, self.no)
        self.yes, self.no = self.yes[0], self.no[0]
        self.merge = cfg.vision_config.spatial_merge_size

    # ---------------- inputs ----------------
    def prompt(self, n_images, question):
        content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": question}]
        msgs = [{"role": "user", "content": content}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    def encode(self, imgs, question):
        enc = self.proc(text=[self.prompt(len(imgs), question)], images=list(imgs), return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def n_tokens(self, img):
        g = self.proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0]
        return int(g.prod().item() // self.merge ** 2), [int(v) for v in g]

    @torch.no_grad()
    def features(self, imgs):
        """Visual tokens of each image, each encoded on its own (exactly independent of other images)."""
        out = []
        for im in imgs:
            ip = self.proc.image_processor(images=[im], return_tensors="pt")
            pv = ip["pixel_values"].to(self.device)
            g = ip["image_grid_thw"].to(self.device)
            f = self.model.model.get_image_features(pv, g, return_dict=True).pooler_output
            out.append(f[0] if isinstance(f, (tuple, list)) else f)
        return out

    @torch.no_grad()
    def patch_embeds(self, img):
        """Patch embeddings (before any vision attention), grouped per merged token: (n_tokens, merge^2, d)."""
        got = {}
        h = self.model.model.visual.patch_embed.register_forward_hook(lambda m, a, o: got.setdefault("x", o))
        try:
            self.features([img])
        finally:
            h.remove()
        x = got["x"].float()
        return x.reshape(-1, self.merge ** 2, x.shape[-1])

    @torch.no_grad()
    def features_joint(self, enc):
        """Visual tokens when all images of a prompt are encoded in one call (the plain HF path)."""
        f = self.model.model.get_image_features(enc["pixel_values"], enc["image_grid_thw"],
                                                return_dict=True).pooler_output
        return list(f)

    def embed(self, enc, feats):
        ids = enc["input_ids"]
        emb = self.model.get_input_embeddings()(ids)
        mask = ids == self.image_token_id
        allf = torch.cat(feats, 0).to(emb.dtype)
        assert int(mask.sum()) == allf.shape[0], (int(mask.sum()), allf.shape)
        emb = emb.masked_scatter(mask[..., None].expand_as(emb), allf)
        pos, _ = self.model.model.get_rope_index(ids, mm_token_type_ids=enc["mm_token_type_ids"],
                                                 image_grid_thw=enc["image_grid_thw"])
        return emb, pos

    def image_spans(self, enc):
        """[(start, end)] of each image's placeholder run in input_ids (end exclusive)."""
        m = (enc["input_ids"][0] == self.image_token_id).cpu().numpy().astype(np.int8)
        d = np.diff(np.concatenate([[0], m, [0]]))
        return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))

    # ---------------- scoring ----------------
    def _yn(self, logits):
        l = logits[0, -1].float()
        return float(l[self.yes] - l[self.no])

    @torch.no_grad()
    def score_plain(self, enc):
        return self._yn(self.model(**enc, logits_to_keep=1, use_cache=False).logits)

    @torch.no_grad()
    def last_logits(self, enc):
        """Full next-token logits at the first answer position (float32, CPU)."""
        return self.model(**enc, logits_to_keep=1, use_cache=False).logits[0, -1].float().cpu()

    @torch.no_grad()
    def score_feats(self, enc, feats):
        emb, pos = self.embed(enc, feats)
        return self._yn(self.model(inputs_embeds=emb, position_ids=pos, logits_to_keep=1,
                                   use_cache=False).logits)

    @torch.no_grad()
    def prefill(self, enc, feats, P):
        """Run tokens [0, P) and return the cache (attention KV + GDN conv/recurrent states)."""
        emb, pos = self.embed(enc, feats)
        out = self.model(inputs_embeds=emb[:, :P], position_ids=pos[:, :, :P], use_cache=True,
                         logits_to_keep=1)
        return out.cache, emb, pos

    @torch.no_grad()
    def continue_from(self, cache, emb, pos, P):
        out = self.model(inputs_embeds=emb[:, P:], position_ids=pos[:, :, P:], cache=cache,
                         use_cache=True, logits_to_keep=1)
        return self._yn(out.logits)

    def recurrent_state(self, cache, i):
        return cache.get_recurrent_state(i)

    def conv_state(self, cache, i):
        return cache.get_conv_state(i)

    def mix_cache(self, base, src, channel, layers=None):
        """Copy of `base` whose `channel` ("attention" | "gdn" | "all") states are taken from `src`,
        in every layer of that channel or only in `layers` (decoder layer indices)."""
        out = copy.deepcopy(base)
        if channel == "all":
            out = self.mix_cache(out, src, "attention", layers)
            return self.mix_cache(out, src, "gdn", layers)
        for i, t in enumerate(self.layer_types):
            if layers is not None and i not in layers:
                continue
            lb, ls = out.layers[i], src.layers[i]
            if channel == "attention" and t == "full_attention":
                lb.keys, lb.values = ls.keys.clone(), ls.values.clone()
            elif channel == "gdn" and t == "linear_attention":
                for k in lb.recurrent_states:
                    if ls.recurrent_states[k] is not None:
                        lb.recurrent_states[k] = ls.recurrent_states[k].clone()
                    if ls.conv_states[k] is not None:
                        lb.conv_states[k] = ls.conv_states[k].clone()
        return out

    # ---------------- captures ----------------
    @contextlib.contextmanager
    def capture(self, rows=(), hidden_rows=(), hidden_means=None, gdn_gates=True):
        """Record, for one forward pass over the full sequence:
        - attn[i]: (heads, len(rows), L) softmax probabilities of query rows, full-attention layer i
        - hid[i]: (len(hidden_rows), d) residual stream after layer i; hmean[name][i]: mean over a position set;
          index -1 is the decoder input (visual tokens as the vision encoder delivers them)
        - gdn[i]: alpha, beta (L, heads); raw read S.q, gate silu(z), gated output at `rows` (len, heads, dv)
        """
        rec = {"attn": {}, "hid": {}, "hmean": {k: {} for k in (hidden_means or {})}, "gdn": {}}
        rows = list(rows)
        hidden_rows = list(hidden_rows)
        hooks = []

        def attn_hook(i):
            def h(mod, args, out):
                w = out[1]
                rec["attn"][i] = None if w is None else w[0][:, rows, :].float().cpu()
            return h

        def store(i, hs):
            if hidden_rows:
                rec["hid"][i] = hs[0, hidden_rows].float().cpu()
            for k, idx in (hidden_means or {}).items():
                rec["hmean"][k][i] = hs[0, idx].float().mean(0).cpu()

        def layer_hook(i):
            def h(mod, args, out):
                store(i, out[0] if isinstance(out, tuple) else out)
            return h

        def input_hook(mod, args, kwargs):
            store(-1, args[0] if args else kwargs["hidden_states"])

        def gdn_hooks(i, m):
            d = rec["gdn"].setdefault(i, {})
            H, dv = m.num_v_heads, m.head_v_dim

            def ha(mod, args, out):
                g = -m.A_log.float().exp() * F.softplus(out.float() + m.dt_bias)
                d["alpha"] = g.exp()[0].cpu()

            def hb(mod, args, out):
                d["beta"] = out.float().sigmoid()[0].cpu()

            def hpre(mod, args):
                x, z = args[0], args[1]
                x = x.reshape(-1, H, dv)
                z = z.reshape(-1, H, dv)
                d["raw"] = x[rows].float().cpu()
                d["gate"] = F.silu(z[rows].float()).cpu()

            def hpost(mod, args, out):
                d["out"] = out.reshape(-1, H, dv)[rows].float().cpu()
            return [m.in_proj_a.register_forward_hook(ha), m.in_proj_b.register_forward_hook(hb),
                    m.norm.register_forward_pre_hook(hpre), m.norm.register_forward_hook(hpost)]

        try:
            if hidden_rows or hidden_means:
                hooks.append(self.layers[0].register_forward_pre_hook(input_hook, with_kwargs=True))
            for i, (t, layer) in enumerate(zip(self.layer_types, self.layers)):
                hooks.append(layer.register_forward_hook(layer_hook(i)))
                if t == "full_attention":
                    hooks.append(layer.self_attn.register_forward_hook(attn_hook(i)))
                elif gdn_gates:
                    hooks += gdn_hooks(i, layer.linear_attn)
            yield rec
        finally:
            for h in hooks:
                h.remove()


def env_info(script_file):
    import os
    import platform
    import transformers
    rev = os.path.join(os.path.dirname(os.path.abspath(script_file)), "..", "..", "REVISION")
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "revision": open(rev).read().strip() if os.path.exists(rev) else None}
    try:
        import fla  # noqa: F401
        env["fla"] = True
    except Exception:
        env["fla"] = False
    return env


def jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, *a, reps=3, **k):
    _sync()
    ts = []
    for _ in range(reps):
        t0 = time.time()
        fn(*a, **k)
        _sync()
        ts.append(time.time() - t0)
    return float(np.median(ts))
