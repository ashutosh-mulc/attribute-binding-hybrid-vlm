"""Manual, hookable forward passes for CLIP-family dual encoders (HF weights).

Every forward is a re-implementation over the HF modules' parameters so that we can
record attention maps, per-head writes into the pooled token, residual streams, and
apply head ablations. `selftest()` checks numerical agreement with HF.
"""
import os, math, json, warnings
import numpy as np
import torch, torch.nn.functional as F
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
torch.set_grad_enabled(False)

MODELS = {
    # key: (hf id, family)
    "clip-b32": ("openai/clip-vit-base-patch32", "clip"),
    "clip-b16": ("openai/clip-vit-base-patch16", "clip"),
    "clip-l14": ("openai/clip-vit-large-patch14", "clip"),
    "laion-b32": ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "clip"),
    "metaclip-b32": ("facebook/metaclip-b32-400m", "clip"),
    "siglip-b16": ("google/siglip-base-patch16-224", "siglip"),
    "siglip2-b16": ("google/siglip2-base-patch16-224", "siglip"),
}


def act_fn(name):
    if name == "quick_gelu":
        return lambda x: x * torch.sigmoid(1.702 * x)
    if name in ("gelu_pytorch_tanh", "gelu_new"):
        return lambda x: F.gelu(x, approximate="tanh")
    return F.gelu


class Enc:
    """Wraps one tower (text or vision) of a dual encoder."""

    def __init__(self, tower, act, n_heads):
        self.t = tower
        self.layers = tower.encoder.layers
        self.act = act
        self.H = n_heads

    def layer(self, l, x, mask=None, rec=None, ablate=None, pool_idx=None, attn_temp=None):
        L = self.layers[l]
        B, T, D = x.shape
        H = self.H; dh = D // H
        a_in = L.layer_norm1(x)
        sa = L.self_attn
        q = sa.q_proj(a_in).view(B, T, H, dh).transpose(1, 2)
        k = sa.k_proj(a_in).view(B, T, H, dh).transpose(1, 2)
        v = sa.v_proj(a_in).view(B, T, H, dh).transpose(1, 2)
        s = (q @ k.transpose(-1, -2)) * (dh ** -0.5)
        if mask is not None:
            s = s + mask
        A = s.softmax(-1)  # B,H,T,T
        if attn_temp is not None:
            A = attn_temp(l, A)
        z = A @ v  # B,H,T,dh
        if ablate is not None and l in ablate:
            for h, mode in ablate[l]:
                if mode == "zero":
                    z[:, h] = 0
                else:  # mean over positions (mean-ablation within sequence)
                    z[:, h] = z[:, h].mean(1, keepdim=True)
        Wo = sa.out_proj.weight  # D, D  (out = z_cat @ Wo^T + b)
        zc = z.transpose(1, 2).reshape(B, T, D)
        out = zc @ Wo.T + sa.out_proj.bias
        if rec is not None:
            if rec.get("attn"):
                rec.setdefault("A", []).append(A.detach().clone())
            if pool_idx is not None and rec.get("heads"):
                # per-head write at pooled position: z_h[pool] @ Wo[:, h]^T   -> B,H,D
                zp = z[torch.arange(B), :, pool_idx]  # B,H,dh
                Woh = Wo.view(D, H, dh).permute(1, 2, 0)  # H,dh,D
                rec.setdefault("head_out", []).append(torch.einsum("bhk,hkd->bhd", zp, Woh))
        h = x + out
        m = L.mlp.fc2(self.act(L.mlp.fc1(L.layer_norm2(h))))
        if rec is not None and pool_idx is not None and rec.get("heads"):
            rec.setdefault("mlp_out", []).append(m[torch.arange(B), pool_idx])
            rec.setdefault("attn_bias", []).append(sa.out_proj.bias.expand(B, D))
        h = h + m
        if rec is not None and rec.get("resid"):
            rec.setdefault("X", []).append(h.detach().clone())
        return h


class DualEncoder:
    def __init__(self, key):
        from transformers import AutoModel, AutoTokenizer, AutoImageProcessor
        hf, fam = MODELS[key]
        self.key, self.fam = key, fam
        self.m = AutoModel.from_pretrained(hf).eval()
        self.tok = AutoTokenizer.from_pretrained(hf)
        try:
            self.proc = AutoImageProcessor.from_pretrained(hf, use_fast=False)
        except Exception:
            self.proc = AutoImageProcessor.from_pretrained(hf)
        tc, vc = self.m.config.text_config, self.m.config.vision_config
        self.T = Enc(self.m.text_model, act_fn(tc.hidden_act), tc.num_attention_heads)
        self.V = Enc(self.m.vision_model, act_fn(vc.hidden_act), vc.num_attention_heads)
        self.nT, self.nV = len(self.T.layers), len(self.V.layers)
        self.causal = fam == "clip"
        self.eos = getattr(tc, "eos_token_id", None)
        if fam == "clip":
            self.eos = self.tok.eos_token_id

    # ---------------- text -----------------
    def tokenize(self, texts):
        if self.fam == "clip":
            b = self.tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
            ids = b["input_ids"]
            pool = (ids == self.eos).int().argmax(-1)
        else:
            b = self.tok([t.lower() if "siglip-" in self.key else t for t in texts], padding="max_length",
                         truncation=True, max_length=64, return_tensors="pt")
            ids = b["input_ids"]
            pool = torch.full((ids.shape[0],), ids.shape[1] - 1)
        return ids, pool

    def text_embed_tokens(self, ids):
        e = self.m.text_model.embeddings
        T = ids.shape[1]
        return e.token_embedding(ids) + e.position_embedding(torch.arange(T)[None])

    def text_head(self, hpool):
        """final LN + projection of a pooled residual vector (B,D)->(B,P)."""
        tm = self.m.text_model
        x = tm.final_layer_norm(hpool)
        if self.fam == "clip":
            return self.m.text_projection(x)
        return tm.head(x)

    def encode_text(self, texts, rec=None, ablate=None, bs=64, attn_temp=None, return_pre=False):
        outs, pres = [], []
        for i in range(0, len(texts), bs):
            ids, pool = self.tokenize(texts[i:i + bs])
            x = self.text_embed_tokens(ids)
            T = ids.shape[1]
            mask = None
            if self.causal:
                mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
            r = rec if rec is not None else None
            for l in range(self.nT):
                x = self.T.layer(l, x, mask=mask, rec=r, ablate=ablate, pool_idx=pool, attn_temp=attn_temp)
            hp = x[torch.arange(x.shape[0]), pool]
            outs.append(self.text_head(hp))
            if return_pre:
                pres.append(self.m.text_model.final_layer_norm(hp))
            if rec is not None:
                rec.setdefault("pool", []).append(pool)
                rec.setdefault("ids", []).append(ids)
                rec.setdefault("final", []).append(x)
        if return_pre:
            return torch.cat(outs), torch.cat(pres)
        return torch.cat(outs)

    # --------------- vision ----------------
    def preprocess(self, images):
        return self.proc(images=images, return_tensors="pt")["pixel_values"]

    def encode_image(self, images=None, pix=None, rec=None, ablate=None, bs=32, patches=False, return_pre=False):
        if pix is None:
            pix = self.preprocess(images)
        outs, pouts, pres = [], [], []
        vm = self.m.vision_model
        for i in range(0, pix.shape[0], bs):
            p = pix[i:i + bs]
            x = vm.embeddings(p)
            if self.fam == "clip":
                x = vm.pre_layrnorm(x)
                pool = torch.zeros(x.shape[0], dtype=torch.long)
            else:
                pool = None
            for l in range(self.nV):
                x = self.V.layer(l, x, rec=rec, ablate=ablate, pool_idx=pool)
            if self.fam == "clip":
                pre = vm.post_layernorm(x[:, 0])
                y = self.m.visual_projection(pre)
                pres.append(pre)
                if patches:
                    pouts.append(self.maskclip_patches(x=x))
            else:
                xn = vm.post_layernorm(x)
                y = vm.head(xn)
                pres.append(y)
                if patches:
                    pouts.append(self.siglip_patches(xn))
            outs.append(y)
        y = torch.cat(outs)
        r = [y]
        if patches:
            r.append(torch.cat(pouts))
        if return_pre:
            r.append(torch.cat(pres))
        return r[0] if len(r) == 1 else tuple(r)

    def maskclip_patches(self, x_prev=None, x=None):
        """Dense patch embeddings in the joint space (simple variant: post-LN + projection of final
        patch tokens). Used only for qualitative grounding maps."""
        vm = self.m.vision_model
        return self.m.visual_projection(vm.post_layernorm(x[:, 1:]))

    def siglip_patches(self, xn):
        h = self.m.vision_model.head
        # apply the MAP head's value/out path to each token (no attention pooling)
        mha = h.attention
        D = xn.shape[-1]
        Wv = mha.in_proj_weight[2 * D:]; bv = mha.in_proj_bias[2 * D:]
        v = xn @ Wv.T + bv
        o = mha.out_proj(v)
        o = o + h.mlp(h.layernorm(o))
        return o

    @property
    def logit_scale(self):
        return float(self.m.logit_scale.exp())


def rec_last_input(*a, **k):
    return None


def nrm(x):
    return x / x.norm(dim=-1, keepdim=True)


def selftest(key="clip-b32"):
    from PIL import Image
    de = DualEncoder(key)
    texts = ["a red square and a blue circle", "a photo of a dog on a beach."]
    mine = de.encode_text(texts)
    if de.fam == "clip":
        b = de.tok(texts, padding=True, return_tensors="pt")
    else:
        b = de.tok([t.lower() if "siglip-" in key else t for t in texts], padding="max_length", max_length=64, return_tensors="pt")
    ref = de.m.get_text_features(**b)
    ref = ref.pooler_output if hasattr(ref, "pooler_output") else ref
    img = Image.fromarray((np.random.RandomState(0).rand(224, 224, 3) * 255).astype("uint8"))
    pix = de.preprocess([img])
    mi = de.encode_image(pix=pix)
    ri = de.m.get_image_features(pixel_values=pix)
    ri = ri.pooler_output if hasattr(ri, "pooler_output") else ri
    print(key, "text maxdiff", float((mine - ref).abs().max()), "img maxdiff", float((mi - ri).abs().max()))
    return de


if __name__ == "__main__":
    import sys
    for k in sys.argv[1:]:
        selftest(k)
