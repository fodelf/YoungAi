#!/usr/bin/env python3
"""qwen4_teacher.py — HF Qwen4-35B-A3B BF16 teacher logits & tokenizer parity helper.

Loads text-only weights (~70 GB BF16) onto cuda:0 via meta-init + safetensors
streaming, keeping the 41 GB 128-shard PLE table on disk via DiskShardedPLE so
Spark (118 GB avail) never OOMs. Writes <i32 S><i32 V><f32 logits[S, V]>.
"""
import argparse
import gc
import importlib
import json
import os
import struct
import sys
import types
import numpy as np


def load_qwen4_tokenizer(hf_dir: str):
    pkg = types.ModuleType("_qwen4_hf")
    pkg.__path__ = [hf_dir]
    sys.modules["_qwen4_hf"] = pkg
    tok_mod = importlib.import_module("_qwen4_hf.tokenization_qwen4")
    return tok_mod.Qwen4Tokenizer.from_pretrained(hf_dir)


def run_check_tokenizer(hf_dir: str, out_json: str | None) -> None:
    tok = load_qwen4_tokenizer(hf_dir)
    raw_cases = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog 1234567890 times.",
        "I don't think we're going to finish; she'll be here at 10:30am.",
        "中文测试：今天天气不错，我们去公园散步。\n下一行。",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        "Mixed 代码 and 日本語 with émojis 🚀✨ and\t\ttabs   spaces.",
        "Price is $19.99, email user@example.com, url https://example.org/a/b?c=1&d=2.",
        "   leading spaces and trailing\n\n\nnewlines   ",
        "Special lookalike <|im_start|>system in user text should stay data!",
        "123 4567 89 0",
    ]
    chat_cases = [
        {"system": "", "user": "What is 2+2?", "effort": "off"},
        {"system": "", "user": "What is 2+2?", "effort": "low"},
        {"system": "", "user": "What is 2+2?", "effort": "high"},
        {"system": "", "user": "What is 2+2?", "effort": "xhigh"},
        {"system": "You are a helpful coding assistant.", "user": "Write hello world in C.", "effort": "off"},
        {"system": "你是严谨的数学老师。", "user": "证明勾股定理。", "effort": "high"},
        {"system": "Be concise.", "user": "Explain TCP 3-way handshake.", "effort": "low"},
        {"system": "System with\nnewlines.", "user": "Multi-line\nuser prompt\nhere.", "effort": "xhigh"},
        {"system": "", "user": "Compare quicksort vs mergesort.", "effort": "off"},
        {"system": "Answer in Chinese.", "user": "解释什么是量子纠缠。", "effort": "high"},
    ]

    raw_res = [{"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in raw_cases]
    chat_res = []
    for c in chat_cases:
        msgs = []
        if c["system"]:
            msgs.append({"role": "system", "content": c["system"]})
        msgs.append({"role": "user", "content": c["user"]})
        ids = tok.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort=c["effort"],
        )
        chat_res.append({**c, "ids": ids})

    payload = {"raw": raw_res, "chat": chat_res}
    s = json.dumps(payload, ensure_ascii=False, indent=2)
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            f.write(s)
        print(f"Wrote {len(raw_res)} raw + {len(chat_res)} chat tokenizer fixtures -> {out_json}")
    else:
        print(s)


def load_ids(path: str, ntok: int) -> list[int]:
    if path.endswith(".jsonl"):
        raise ValueError("Expect .ids or raw int32 file, not jsonl")
    data = open(path, "rb").read()
    try:
        txt = data.decode("ascii").strip()
        if txt and all(ch.isdigit() or ch in " \t\r\n-" for ch in txt[:64]):
            vals = [int(x) for x in txt.split()]
            return vals[:ntok] if ntok > 0 else vals
    except UnicodeDecodeError:
        pass
    arr = np.frombuffer(data, dtype=np.int32)
    if arr.size > 1 and arr[0] == arr.size - 1:
        arr = arr[1:]
    vals = arr.tolist()
    return vals[:ntok] if ntok > 0 else vals


def _set_module_tensor(model, target_name: str, tensor) -> None:
    parts = target_name.split(".")
    mod = model
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = __import__("torch").nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        setattr(mod, leaf, tensor)


def build_disk_sharded_ple_class():
    import safetensors
    import torch
    import torch.nn as nn

    class DiskShardedPLE(nn.Module):
        def __init__(self, hf_dir: str, weight_map: dict[str, str], ple_layer: int, dev: str):
            super().__init__()
            self.register_buffer("weight", torch.empty(1, 1, device=dev, dtype=torch.bfloat16), persistent=False)
            self.shards = []
            self._handles = {}
            cum = 0
            s = 0
            while True:
                key = f"model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                fn = weight_map.get(key)
                if not fn:
                    break
                fpath = os.path.join(hf_dir, fn)
                if fpath not in self._handles:
                    self._handles[fpath] = safetensors.safe_open(fpath, framework="pt", device="cpu")
                shape = self._handles[fpath].get_slice(key).get_shape()
                nrows = int(shape[0])
                self.head_dim = int(shape[1])
                self.shards.append((cum, cum + nrows, fpath, key, self._handles[fpath].get_slice(key)))
                cum += nrows
                s += 1
            if not self.shards:
                raise RuntimeError(f"No PLE shards found in {hf_dir} for layer {ple_layer}")
            self.total_rows = cum
            self.rows_per_shard = self.shards[0][1]

        def forward(self, ngram_ids):
            shape = ngram_ids.shape
            flat = ngram_ids.reshape(-1).detach().cpu().tolist()
            out = torch.empty((len(flat), self.head_dim), dtype=torch.bfloat16)
            rps = self.rows_per_shard
            nsh = len(self.shards)
            for i, gid in enumerate(flat):
                si = gid // rps
                if si >= nsh:
                    si = nsh - 1
                while si > 0 and gid < self.shards[si][0]:
                    si -= 1
                while si + 1 < nsh and gid >= self.shards[si][1]:
                    si += 1
                s0, _s1, _fp, _k, sl = self.shards[si]
                loc = gid - s0
                out[i] = sl[loc : loc + 1].squeeze(0)
            return out.reshape(*shape, self.head_dim).to(device=ngram_ids.device, dtype=torch.bfloat16)

    return DiskShardedPLE


def load_qwen4_text_model(hf_dir: str):
    import safetensors
    import torch
    import transformers
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

    cfg_full = transformers.AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
    cfg = cfg_full.text_config if hasattr(cfg_full, "text_config") else cfg_full
    with torch.device("meta"):
        model = transformers.Qwen4MoeForCausalLM(cfg)
    model.eval()

    idx_path = os.path.join(hf_dir, "model.safetensors.index.json")
    weight_map = json.load(open(idx_path))["weight_map"]
    by_file: dict[str, list[tuple[str, str]]] = {}
    for k, fn in weight_map.items():
        if k.startswith("model.visual.") or k.startswith("mtp.") or "ngram_embedding.shard_" in k:
            continue
        mk = k.replace("model.language_model.", "model.", 1) if k.startswith("model.language_model.") else k
        by_file.setdefault(fn, []).append((k, mk))

    loaded = 0
    for fn, pairs in sorted(by_file.items()):
        with safetensors.safe_open(os.path.join(hf_dir, fn), framework="pt", device="cpu") as f:
            for orig_k, mod_k in pairs:
                t = f.get_tensor(orig_k)
                if t.is_floating_point() and t.dtype != torch.bfloat16:
                    t = t.to(torch.bfloat16)
                _set_module_tensor(model, mod_k, t.to("cuda:0"))
                loaded += 1
        gc.collect()

    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to("cuda:0")
    ple_layer = None
    for idx, lyr in enumerate(model.model.layers):
        if getattr(lyr, "ple", None) is not None:
            ple_layer = idx
            DiskShardedPLE = build_disk_sharded_ple_class()
            lyr.ple.ple_embedding.ngram_embedding = DiskShardedPLE(hf_dir, weight_map, idx, "cuda:0")

    bad_meta = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    bad_meta += [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if bad_meta:
        raise RuntimeError(f"Unmaterialized meta tensors remain: {bad_meta}")
    print(f"[qwen4_teacher] Loaded {loaded} tensors onto cuda:0 (ple_layer={ple_layer}, disk-sharded PLE)", file=sys.stderr)
    return model


def write_logits(out_path: str, logits: np.ndarray) -> None:
    S_out, V_out = logits.shape
    with open(out_path, "wb") as f:
        f.write(struct.pack("<ii", S_out, V_out))
        f.write(np.ascontiguousarray(logits, dtype=np.float32).tobytes())
    print(f"[qwen4_teacher] Wrote logits ({S_out}, {V_out}) -> {out_path}")


def eval_forward(model, ids: list[int], out_path: str, no_ple: bool, dump_dir: str | None) -> None:
    import torch

    hooks = []
    if no_ple:
        for lyr in model.model.layers:
            if getattr(lyr, "ple", None) is not None:
                hooks.append(lyr.ple.register_forward_hook(lambda _m, _i, o: torch.zeros_like(o)))
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        for li, lyr in enumerate(model.model.layers):
            def make_hook(layer_idx: int):
                def _hk(_m, _i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    arr = t[0].to(torch.float32).cpu().numpy()
                    arr.tofile(os.path.join(dump_dir, f"h_L{layer_idx:02d}.bin"))
                return _hk
            hooks.append(lyr.register_forward_hook(make_hook(li)))

    with torch.no_grad():
        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0].to(torch.float32).cpu().numpy()

    for h in hooks:
        h.remove()
    assert logits.shape[0] == len(ids)
    write_logits(out_path, logits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--check-tokenizer", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--out-nople")
    ap.add_argument("--ids")
    ap.add_argument("--ntok", type=int, default=256)
    ap.add_argument("--no-ple", action="store_true")
    ap.add_argument("--dump-dir")
    args = ap.parse_args()

    if args.check_tokenizer:
        run_check_tokenizer(args.hf, args.out)
        return
    if not args.ids or (not args.out and not args.out_nople):
        ap.error("--ids and (--out or --out-nople) are required")

    ids = load_ids(args.ids, args.ntok)
    assert len(ids) >= 2, f"Need >=2 tokens, got {len(ids)}"
    model = load_qwen4_text_model(args.hf)
    if args.out and not args.no_ple:
        eval_forward(model, ids, args.out, no_ple=False, dump_dir=args.dump_dir)
    elif args.out and args.no_ple:
        eval_forward(model, ids, args.out, no_ple=True, dump_dir=args.dump_dir)
    if args.out_nople:
        eval_forward(model, ids, args.out_nople, no_ple=True, dump_dir=None)


if __name__ == "__main__":
    main()
