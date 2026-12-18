#!/usr/bin/env python3
"""3-way McNemar comparison across v1 (pre_v3), v6, and v7 on MATH-500."""
import json
from collections import Counter

V1 = "/home/fodelf/qwen4_eval/results_think_pre_stageB_v3/math500.jsonl"
V6 = "/home/fodelf/qwen4_eval/results_think_v6/math500.jsonl"
V7 = "/home/fodelf/qwen4_eval/results_think_v7/math500.jsonl"


def load_map(path: str) -> dict:
    m = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            m[str(r["id"])] = r
    return m


def main() -> None:
    d1 = load_map(V1)
    d6 = load_map(V6)
    d7 = load_map(V7)
    ids = sorted(set(d1) & set(d6) & set(d7))
    print(f"Matched MATH-500 items: {len(ids)}")
    for name, d in [("v1(pre_v3)", d1), ("v6", d6), ("v7", d7)]:
        ok = sum(1 for k in ids if d[k].get("correct"))
        cl = sum(1 for k in ids if d[k].get("think_closed"))
        print(f"  {name:12s}: {ok}/{len(ids)} ({100*ok/len(ids):.2f}%), think_closed={cl}/{len(ids)}")

    c_1v7 = Counter((bool(d1[k].get("correct")), bool(d7[k].get("correct"))) for k in ids)
    c_6v7 = Counter((bool(d6[k].get("correct")), bool(d7[k].get("correct"))) for k in ids)
    print("McNemar v1 -> v7:", dict(c_1v7), f"fixed={c_1v7[(False, True)]} regressed={c_1v7[(True, False)]} net={c_1v7[(False, True)] - c_1v7[(True, False)]:+d}")
    print("McNemar v6 -> v7:", dict(c_6v7), f"fixed={c_6v7[(False, True)]} regressed={c_6v7[(True, False)]} net={c_6v7[(False, True)] - c_6v7[(True, False)]:+d}")

    recovered = sum(1 for k in ids if d1[k].get("correct") and not d6[k].get("correct") and d7[k].get("correct"))
    v6_reg_tot = sum(1 for k in ids if d1[k].get("correct") and not d6[k].get("correct"))
    novel = sum(1 for k in ids if not d1[k].get("correct") and not d6[k].get("correct") and d7[k].get("correct"))
    print(f"Recovered from v6's {v6_reg_tot} regressions vs v1: {recovered}/{v6_reg_tot} | Net novel solves (both v1 & v6 wrong): {novel}")


if __name__ == "__main__":
    main()
