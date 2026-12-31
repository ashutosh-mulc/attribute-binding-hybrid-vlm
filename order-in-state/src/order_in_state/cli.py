from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")


def doctor():
    import torch, transformers
    print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
    if not torch.cuda.is_available():
        print("NO GPU visible to torch. On an H100 this usually means the driver is older than 525 or the job has no GPU allocated (check nvidia-smi).")
        return 1
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    (x @ x).sum().item()
    fast_kernel()
    print("GPU ok:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB")
    return 0


def _plain(f):
    """The PyTorch version that transformers wraps to put a faster kernel in its place."""
    import inspect
    while not (inspect.isfunction(f) and "chunk_size" in inspect.signature(f, follow_wrapped=False).parameters):
        g = f if inspect.isfunction(f) else type(f).forward
        inner = getattr(g, "__wrapped__", None) or next((c.cell_contents for c in g.__closure__ or () if callable(c.cell_contents) and getattr(c.cell_contents, "__module__", "").startswith("transformers")), None)
        assert inner is not None, "plain version not found"
        f = inner
    return f


def fast_kernel():
    """Is flash-linear-attention used, and does it agree with the plain PyTorch version on this GPU?"""
    import time, torch
    from .gdn import M, rule
    plain = _plain(M.torch_chunk_gated_delta_rule)
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(8, 450, h, 128, generator=g).cuda() for h in (16, 16, 32))
    d, b = (-0.03 * torch.rand(8, 450, 32, generator=g)).cuda(), torch.rand(8, 450, 32, generator=g).cuda()
    kw = dict(g=d, beta=b, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    ref = plain(q, k, v, **kw)
    if "fla" not in sys.modules:
        print("DeltaNet layers: plain PyTorch version, as intended. The 'much slower' warning is expected.")
        return
    try:
        new = rule(q, k, v, d, b)
        off = max(((x - y).abs().max() / y.abs().max()).item() for x, y in zip(new, ref))
        def ms(f):
            f(); torch.cuda.synchronize(); t = time.time(); [f() for _ in range(10)]; torch.cuda.synchronize()
            return (time.time() - t) * 100
        print(f"fast DeltaNet kernel IS INSTALLED and will be used, {ms(lambda: rule(q, k, v, d, b)):.1f} ms against {ms(lambda: plain(q, k, v, **kw)):.1f} ms, largest relative difference {off:.0e}" + ("" if off < 1e-5 else ". Remove it for the paper's runs: uv pip uninstall flash-linear-attention fla-core"))
    except Exception as e:
        print(f"fast DeltaNet kernel: BROKEN here ({type(e).__name__}: {e}). Use the slower one: uv pip uninstall flash-linear-attention fla-core")
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(prog="ois")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("doctor", help="check the GPU and the environment")
    f = s.add_parser("fetch", help="download model weights"); f.add_argument("models", nargs="+"); f.add_argument("--dest", help="plain folder to copy elsewhere")
    r = s.add_parser("run", help="run the experiments (safe to rerun: finished items are skipped)")
    r.add_argument("--model", required=True, help="hub name or local folder")
    r.add_argument("--preset", default="full", choices=["smoke", "pilot", "full"])
    r.add_argument("--only", nargs="*"); r.add_argument("--out", default="results"); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--batch-size", type=int, default=32); r.add_argument("--image-folder", help="your own photos, named label__anything.jpg")
    r.add_argument("--pairs", type=int, help="override the number of content pairs in every experiment")
    r.add_argument("--words", nargs="*", help="order words for the routes experiment, e.g. first last (default: all eight)")
    r.add_argument("--image-size", type=int, default=256, help="multiple of 32; smaller is faster")
    r.add_argument("--data", nargs="*", default=["docci", "squad"], choices=["docci", "squad", "mention", "clevr", "gqa", "drawn"], help="datasets; 'mention' = the SQuAD paragraphs, asked whether they mention a phrase; 'drawn' = shapes drawn by code and template sentences")
    r.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], help="default: bfloat16 on a GPU, float32 for the text hybrids")
    r.add_argument("--brief", action="store_true", help="routes and apart: only the conditions that combos does not cover")
    d = s.add_parser("prepare", help="rebuild data/ from the official releases (docci and squad ship with the package)")
    d.add_argument("names", nargs="+", choices=["docci", "squad", "clevr", "gqa"]); d.add_argument("--out", default="data"); d.add_argument("--docci-archive", help="docci_images.tar.gz, if you already have it")
    q = s.add_parser("report", help="tables, figures and verdicts"); q.add_argument("--results", default="results"); q.add_argument("--preset", default="full")
    z = s.add_parser("digest", help="everything worth sending, on one screen"); z.add_argument("--results", nargs="+", default=["results"]); z.add_argument("--out", default="digest.txt")
    y = s.add_parser("check", help="read a digest that was typed or copied, and find mistyped lines"); y.add_argument("file")
    w = s.add_parser("cache", help="which models and photographs are already on this machine; never downloads"); w.add_argument("models", nargs="*"); w.add_argument("--docci-dir")
    g = s.add_parser("figures", help="draw the motivation figures (no model needed)"); g.add_argument("--out", default="figures"); g.add_argument("--ext", default="pdf")
    a = p.parse_args()
    if a.cmd == "doctor":
        sys.exit(doctor())
    if a.cmd == "figures":
        from .toy_figures import build
        build(a.out, a.ext)
    elif a.cmd == "prepare":
        from .prepare import build
        build(a.names, a.out, a.docci_archive)
    elif a.cmd == "fetch":
        from .model import fetch
        fetch(a.models, a.dest)
    elif a.cmd == "cache":
        from .cache import photos, show
        bad, left = show(a.models), photos(extra=a.docci_dir)
        if left:
            print("  MISSING photographs. Either set DOCCI_DIR to a folder with the original test_*.jpg files, or unzip docci-photos-1.zip and docci-photos-2.zip next to this folder, or allow the 7 GB download with DOWNLOAD=1.")
        sys.exit(int(bool(bad or left)))
    elif a.cmd == "digest":
        from .digest import build
        build(a.results, a.out)
    elif a.cmd == "check":
        from .digest import check
        sys.exit(check(a.file))
    elif a.cmd == "run":
        from .experiments import run_all
        from . import data
        data.SIZE = a.image_size
        run_all(a.model, a.preset, a.out, a.seed, a.image_folder, a.only, a.batch_size, a.pairs, a.words, a.data, a.dtype, a.brief)
    else:
        from .report import build
        build(a.results, a.preset)


if __name__ == "__main__":
    main()
