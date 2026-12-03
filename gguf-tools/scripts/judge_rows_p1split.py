#!/usr/bin/env python3
# judge_rows_p1split.py — 把 judge 的 Same top 缺口按【教师 top-1 概率 p1】拆成两桶(2026-11-05): p1 ≥ 0.5 = 教师自信、学生跟错 = "可修位";
#   p1 < 0.5 = 教师自己拿不准、argmax 是抛硬币。多臂时再报 B 对 A 在自信桶里修好/弄坏了多少位。
#
# 用法(spark ~/ds4-main):
#   ~/v41env/bin/python gguf-tools/scripts/judge_rows_p1split.py --teacher gguf/v41judge/teacher_code_judge_n15360_DeepSeek-V4.1-Flash-1017.bin \
#       vl047=gguf/v41judge/stu_code_judge_n15360_…pt-vl047_ckpt_e01v17.rows vl048=…vl048….rows [--p1 0.5]
# 教师 bin = 8 字节头 + S×129280 float32 **logits**(不是概率, 要 softmax); p1 逐行算一次缓存到 <bin>.p1.f32, 下次直接读。
# .rows 列(anchor_metrics --row-out): pos kld smin same ref命中 stu命中 ref_argmax stu_argmax ref_nll stu_nll; same = 第 4 列, 教师 argmax 第 7 列。
#   自检: bin 的 argmax 必须与 rows 的 ref_argmax 逐行一致(≥ 99.9%), 不一致 = bin 与 rows 不是同一份教师, 停。
#
# 为什么要这把尺: 11-05 凌晨 45 轮 top-20 KL 循环 Σmin 一路升而 Same 钉在 85.9, 拆开才看见 75% 的不同位在 p1 < 0.5 桶(追不动也不该追),
#   自信桶 552 位两条链都没动 —— 边际项(margin)就是冲这 552 位去的, 每轮看它减多少、拿不准桶有没有被搅乱。
# 不做数值链: 只读文本/只算计数; 判决仍只认 anchor_metrics 的五指标。
import argparse, os, sys
import numpy as np

V = 129280
HDR = 8


def teacher_p1(path):
    cache = path + ".p1.f32"
    if os.path.exists(cache):
        return np.fromfile(cache, dtype=np.float32), None
    n = (os.path.getsize(path) - HDR) // (4 * V)
    p1 = np.empty(n, dtype=np.float32); am = np.empty(n, dtype=np.int32)
    with open(path, "rb") as f:
        f.seek(HDR)
        step = 256
        for s in range(0, n, step):
            z = np.fromfile(f, dtype=np.float32, count=min(step, n - s) * V).reshape(-1, V)
            m = z.max(axis=1, keepdims=True); e = np.exp(z - m)
            p1[s:s + len(z)] = (e.max(axis=1) / e.sum(axis=1)); am[s:s + len(z)] = z.argmax(axis=1)
    p1.tofile(cache); am.astype(np.int32).tofile(path + ".argmax.i32")
    return p1, am


def load_rows(path):
    same, ref, stu = [], [], []
    with open(path) as f:
        for ln in f:
            c = ln.split()
            if len(c) < 8 or not c[0].isdigit():
                continue
            same.append(int(c[3])); ref.append(int(c[6])); stu.append(int(c[7]))
    return np.array(same, dtype=np.int8), np.array(ref, dtype=np.int32), np.array(stu, dtype=np.int32)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--teacher", required=True); a.add_argument("--p1", type=float, default=0.5); a.add_argument("arms", nargs="+")
    a = a.parse_args()
    p1, am = teacher_p1(a.teacher)
    if am is None and os.path.exists(a.teacher + ".argmax.i32"):
        am = np.fromfile(a.teacher + ".argmax.i32", dtype=np.int32)
    conf = p1 >= a.p1
    arms = []
    for x in a.arms:
        name, path = x.split("=", 1)
        same, ref, stu = load_rows(path)
        if len(same) != len(p1):
            sys.exit(f"{name}: rows {len(same)} 行 ≠ 教师 {len(p1)} 行")
        if am is not None:
            agree = float((am == ref).mean())
            if agree < 0.999:
                sys.exit(f"{name}: bin argmax 与 rows ref_argmax 只有 {agree:.4f} 一致, 不是同一份教师")
        miss = same == 0
        arms.append((name, miss))
        print(f"{name}: Same {100 * (1 - miss.mean()):.2f}%  不同 {miss.sum()}  其中教师 p1≥{a.p1:g} 可修位 {int((miss & conf).sum())}  "
              f"p1<{a.p1:g} {int((miss & ~conf).sum())}  (自信位共 {int(conf.sum())}, 全追平上限 {100 * (1 - (miss & ~conf).mean()):.2f}%)")
    n0, m0 = arms[0]
    for name, m in arms[1:]:
        fixed, broke = int((m0 & ~m & conf).sum()), int((~m0 & m & conf).sum())
        fx2, br2 = int((m0 & ~m & ~conf).sum()), int((~m0 & m & ~conf).sum())
        print(f"{name} 对 {n0}: 自信桶 修好 {fixed} / 弄坏 {broke} (净 {fixed - broke:+d});  拿不准桶 修好 {fx2} / 弄坏 {br2} (净 {fx2 - br2:+d})")


if __name__ == "__main__":
    main()
