"""Real GPT-2 small, end to end: export its weights for gpt2.cu, run Hugging Face as the reference, compare.

    python L2_gpu/gpt2_hf.py export    data/gpt2.bin                 # OpenAI's GPT-2 small weights, our layout
    python L2_gpu/gpt2_hf.py reference data/gpt2_prompt.bin --n 200  # prompt tokens + HF greedy text and speed
    bin/gpt2 data/gpt2.bin data/gpt2_prompt.bin results/T4_gpt2_ours.json
    python L2_gpu/gpt2_hf.py compare                                 # same tokens? same logits? tokens per second

Weight file (little-endian): b"GPT2", int32 n_layer, d, n_head, d_ff, vocab, vocab_padded, n_ctx; then per layer the
12 arrays of spec/layer.py's golden file in the same order (ln1 g/b, W_qkv [d, 3d], b_qkv, W_o, b_o, ln2 g/b, W_1,
b_1, W_2, b_2: Hugging Face's Conv1D already stores x @ W layouts); then wte [vocab, d], wpe [n_ctx, d], ln_f g/b.
All float32. GPT-2's c_attn output is [q | k | v], each split into heads of 64: the layout decode.cu uses.

Prompt file: int32 prompt_len, n_new, then the prompt's token ids.
"""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROMPT = (
    "In a shocking finding, scientists discovered a herd of unicorns living in a remote, previously unexplored "
    "valley, in the Andes Mountains. Even more surprising to the researchers was the fact that the unicorns spoke "
    "perfect English."
)
LAYER_KEYS = [
    "ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias",
    "ln_2.weight", "ln_2.bias", "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias",
]  # fmt: skip


def export(model, path: Path) -> None:
    """Write a transformers GPT2LMHeadModel's weights in the layout gpt2.cu reads."""
    c = model.config
    sd = {k: v.detach().float().cpu().numpy() for k, v in model.transformer.state_dict().items()}
    vpad = (c.vocab_size + 63) // 64 * 64  # the matrix-vector kernels work on 64-column tiles
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"GPT2")
        f.write(struct.pack("<7i", c.n_layer, c.n_embd, c.n_head, 4 * c.n_embd, c.vocab_size, vpad, c.n_positions))
        for i in range(c.n_layer):
            for k in LAYER_KEYS:
                f.write(np.ascontiguousarray(sd[f"h.{i}.{k}"], dtype="<f4").tobytes())
        for k in ["wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias"]:
            f.write(np.ascontiguousarray(sd[k], dtype="<f4").tobytes())
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB): {c.n_layer} layers, d={c.n_embd}, vocab {c.vocab_size}")


def write_prompt(path: Path, ids: list[int], n_new: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack(f"<{2 + len(ids)}i", len(ids), n_new, *ids))


def read_prompt(path: Path) -> tuple[list[int], int]:
    raw = path.read_bytes()
    plen, n_new = struct.unpack("<2i", raw[:8])
    return list(struct.unpack(f"<{plen}i", raw[8 : 8 + 4 * plen])), n_new


def hf_greedy(model, ids: list[int], n: int, device: str, extra: dict | None = None, warm: int = 1):
    """Greedy generation with Hugging Face, the KV cache on. Returns new tokens, median seconds per new token, and the
    logits at the last prompt position. Each token's time is stamped by a logits processor after a CUDA sync (the
    generate loop syncs every token anyway), and the median gap between tokens is taken: the prompt, the first token
    and any recompilation are left out, the same way for every variant."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    class Stamp(LogitsProcessor):
        def __init__(self):
            self.t = []

        def __call__(self, input_ids, scores):
            if device == "cuda":
                torch.cuda.synchronize()
            self.t.append(time.perf_counter())
            return scores

    x = torch.tensor([ids], device=device)
    kw = dict(max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=50256, **(extra or {}))
    with torch.no_grad():
        logits = model(x).logits[0, -1].float().cpu().numpy()
        for _ in range(warm):
            model.generate(x, **kw)
        st = Stamp()
        out = model.generate(x, logits_processor=LogitsProcessorList([st]), **kw)
    gaps = np.diff(st.t)
    return out[0, len(ids) :].tolist(), float(np.median(gaps)), logits


def hf_variants(model, device: str):
    """(name, model, [attempts of extra generate kwargs], warm-up runs). Eager FP32 and FP16, as most people run it;
    then Hugging Face's fastest documented batch-1 setup: a static KV cache, with which generate() compiles the model
    itself (torch.compile, mode "reduce-overhead": each decode step replayed as a CUDA graph, like ours). If that
    fails on this GPU or version, compile without CUDA graphs, then the static cache alone."""
    import torch
    from transformers import CompileConfig

    yield "hf_fp32", model.to(device=device, dtype=torch.float32), [{}], 1
    yield "hf_fp16", model.to(device=device, dtype=torch.float16), [{}], 1
    if device == "cuda":
        static = {"cache_implementation": "static"}
        attempts = [
            static,  # generate() auto-compiles with its default CompileConfig: mode "reduce-overhead"
            {**static, "compile_config": CompileConfig(mode="default")},
            {**static, "disable_compile": True},
        ]
        yield "hf_fp16_compiled", model, attempts, 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "reference", "compare"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--n", type=int, default=200, help="new tokens to generate")
    ap.add_argument("--prompt", default=PROMPT)
    a = ap.parse_args()
    res = ROOT / "results"

    if a.cmd == "compare":
        return compare(res)

    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
    if a.cmd == "export":
        return export(model, Path(a.path or ROOT / "data/gpt2.bin"))

    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    ids = tok(a.prompt)["input_ids"]
    write_prompt(Path(a.path or ROOT / "data/gpt2_prompt.bin"), ids, a.n)
    ref = {"prompt": a.prompt, "prompt_ids": ids, "device": torch.cuda.get_device_name() if device == "cuda" else "cpu"}
    for name, m, attempts, warm in hf_variants(model, device):
        t0, errors = time.perf_counter(), []
        for extra in attempts:
            try:
                if hasattr(m, "_compiled_call"):
                    del m._compiled_call  # a failed compile must not be reused by the next attempt
                new, sec, logits = hf_greedy(m, ids, a.n, device, extra, warm)
                break
            except Exception as e:  # noqa: BLE001  (report it and try the next setup)
                errors.append(f"{extra}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
                print(f"{name}: setup {extra} failed: {errors[-1]}")
        else:
            ref[name] = {"error": errors}
            continue
        setup = {k: str(v) for k, v in extra.items()}
        setup["compiled_by_generate"] = hasattr(m, "_compiled_call")
        ref[name] = {"ids": new, "seconds_per_token": sec, "setup": setup, "wall_seconds": time.perf_counter() - t0}
        if errors:
            ref[name]["failed_setups"] = errors
        if name == "hf_fp32":
            logits.astype("<f4").tofile(ROOT / "data/gpt2_ref_logits.bin")
        print(f"{name}: {1 / sec:7.1f} tokens/s  ({sec * 1e3:.2f} ms per token, batch 1)  {setup}")
    teacher = ids + ref["hf_fp32"]["ids"]  # for teacher forcing in gpt2.cu: total length, prompt length, ids
    (ROOT / "data/gpt2_teacher.bin").write_bytes(struct.pack(f"<{2 + len(teacher)}i", len(teacher), len(ids), *teacher))
    res.mkdir(exist_ok=True)
    (res / "T4_gpt2_hf.json").write_text(json.dumps(ref, indent=1))
    print(f"wrote {res / 'T4_gpt2_hf.json'} and data/gpt2_ref_logits.bin; prompt: {len(ids)} tokens")


def first_diff(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def compare(res: Path) -> None:
    from transformers import GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    ref = json.loads((res / "T4_gpt2_hf.json").read_text())
    ref_logits = np.fromfile(ROOT / "data/gpt2_ref_logits.bin", dtype="<f4")
    top5 = lambda v: list(np.argsort(-v)[:5])  # noqa: E731
    summary = {"prompt": ref["prompt"], "versions": {}}
    for name in [k for k in ref if k.startswith("hf_") and "ids" in ref[k]]:
        summary["versions"][name] = {"tokens_per_s": 1 / ref[name]["seconds_per_token"]}
    runs = {}
    for w in ["fp16", "int8"]:
        path = res / f"T4_gpt2_ours{'_int8' if w == 'int8' else ''}.json"
        if not path.exists():
            continue
        o = runs[w] = json.loads(path.read_text())
        lg = np.fromfile(ROOT / f"data/gpt2_our_logits{'_int8' if w == 'int8' else ''}.bin", dtype="<f4")
        lg = lg[: len(ref_logits)]
        err = float(np.abs(lg - ref_logits).max() / np.abs(ref_logits).max())
        print(f"\nours {w}: logits at the last prompt position vs HF FP32: max |diff| / max |logit| = {err:.1e}; "
              f"top-5 tokens {'identical' if top5(lg) == top5(ref_logits) else 'DIFFER'}")  # fmt: skip
        n = len(o["ids"])
        v = summary["versions"][f"ours_{w}"] = {
            "tokens_per_s": 1 / o["seconds_per_token"],
            "gb_per_s": o["bytes_per_token"] / o["seconds_per_token"] / 1e9,
            "mb_per_token": o["bytes_per_token"] / 1e6,
            "logits_rel_err_vs_fp32": err,
            "top5_identical": top5(lg) == top5(ref_logits),
        }
        for name in [k for k in ref if k.startswith("hf_") and "ids" in ref[k]]:
            same = first_diff(o["ids"], ref[name]["ids"])
            v[f"same_tokens_as_{name}"] = same
            print(f"  tokens equal {name}'s for the first {same} of {n}")
        if o.get("teacher_top1_agreement", -1) >= 0:
            v["teacher_top1_agreement"] = o["teacher_top1_agreement"]
            v["teacher_perplexity"] = o["teacher_perplexity"]
            print(f"  on Hugging Face FP32's text: our argmax = its next token {100 * o['teacher_top1_agreement']:.1f}%"
                  f" of the time; perplexity {o['teacher_perplexity']:.3f}")
    if "int8" in runs and "fp16" in runs:
        same = first_diff(runs["int8"]["ids"], runs["fp16"]["ids"])
        summary["versions"]["ours_int8"]["same_tokens_as_ours_fp16"] = same
        print(f"\nours int8 tokens equal ours fp16's for the first {same} of {len(runs['int8']['ids'])}")
    print("\nbatch-1 generation speed (after the prompt):")
    for name, v in summary["versions"].items():
        extra = f"  {v['gb_per_s']:.0f} GB/s, {v['mb_per_token']:.0f} MB per token" if "gb_per_s" in v else ""
        print(f"  {name:18s} {v['tokens_per_s']:8.1f} tokens/s{extra}")
    print("\n--- prompt ---\n" + ref["prompt"])
    for w, o in runs.items():
        print(f"--- ours, {w} weights ---\n" + tok.decode(o["ids"]))
        summary[f"text_ours_{w}"] = tok.decode(o["ids"])
    summary["text_hf_fp32"] = tok.decode(ref["hf_fp32"]["ids"])
    (res / "T4_gpt2.json").write_text(json.dumps(summary, indent=1))
    print(f"\nwrote {res / 'T4_gpt2.json'}")


if __name__ == "__main__":
    main()
