#!/usr/bin/env python3
"""qwen4_tok_consts.py — Pack Qwen4 tokenizer-compat/tokenizer.json + tokenizer_config.json into TOKC v1 binary."""
import json
import struct
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit("Usage: qwen4_tok_consts.py <hf-dir> <out-tokc.bin>")

hf, out = Path(sys.argv[1]), Path(sys.argv[2])
tj_path = hf / "tokenizer-compat" / "tokenizer.json"
if not tj_path.exists():
    tj_path = hf / "tokenizer.json"
t = json.loads(tj_path.read_text(encoding="utf-8"))
cfg = json.loads((hf / "config.json").read_text(encoding="utf-8"))
tcfg = json.loads((hf / "tokenizer_config.json").read_text(encoding="utf-8"))
vocab_size = int(cfg.get("text_config", cfg)["vocab_size"])

vocab, merges, added = t["model"]["vocab"], t["model"]["merges"], t.get("added_tokens", [])
toks = [None] * vocab_size
for s, i in vocab.items():
    toks[int(i)] = s
for a in added:
    toks[int(a["id"])] = a["content"]
dec = tcfg.get("added_tokens_decoder", {})
for k, v in dec.items():
    i = int(k)
    content = v["content"] if isinstance(v, dict) else str(v)
    if i < vocab_size:
        toks[i] = content
for i in range(vocab_size):
    if toks[i] is None:
        toks[i] = f"<|reserved_token_{i}|>"
if merges and isinstance(merges[0], list):
    merges = [f"{a} {b}" for a, b in merges]

out.parent.mkdir(parents=True, exist_ok=True)
with out.open("wb") as f:
    f.write(b"TOKC" + struct.pack("<3I", 1, vocab_size, len(merges)))
    for s in toks:
        b = s.encode("utf-8")
        f.write(struct.pack("<I", len(b)) + b)
    for s in merges:
        b = s.encode("utf-8")
        f.write(struct.pack("<I", len(b)) + b)
print(f"[qwen4_tok_consts] -> {out}: {vocab_size} tokens / {len(merges)} merges")
