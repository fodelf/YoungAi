#!/usr/bin/env python3
"""Synthesize 80 original Python trace prompts (Track C) and 55 original verified math prompts (Track M) with 0 test overlap."""
import json
import math
import random
from fractions import Fraction
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams


def exec_func(code: str, call_args: str):
    ns = {}
    exec(code, ns)
    fn = ns["f"]
    args = eval(f"({call_args},)", {"__builtins__": {}}, {})
    return fn(*args)


def fmt_code_prompt(code: str, call_args: str) -> str:
    return (
        "Trace the execution of the Python function `f` step by step on the given call, "
        "carefully tracking string indices, slice bounds, list mutations, and intermediate values.\n\n"
        "[PYTHON]\n"
        f"{code.strip()}\n"
        f"assert f({call_args}) == ??\n"
        "[/PYTHON]\n\n"
        "Provide your concise final result inside `[ANSWER]` and `[/ANSWER]` tags using a single Python literal, formatted as:\n"
        "[ANSWER]\n"
        f"assert f({call_args}) == <literal>\n"
        "[/ANSWER]"
    )


def build_track_c() -> list[dict]:
    cases = [
        # --- Group A: split / rsplit / partition / join / replace (16) ---
        ("C01", "def f(txt, sep, k):\n    parts = txt.rsplit(sep, maxsplit=k)\n    return [p if p else '_' for p in parts]", "'x--y--z--w', '--', 2"),
        ("C02", "def f(s, d):\n    items = s.split(d)\n    return '|'.join(reversed([x.strip() for x in items]))", "' alpha : beta : : gamma ', ':'"),
        ("C03", "def f(line, mark):\n    a, b, c = line.rpartition(mark)\n    return (len(a), b, c)", "'root/var/log/syslog', '/'"),
        ("C04", "def f(line, mark):\n    a, b, c = line.partition(mark)\n    return [a, b, c]", "'no-delim-here', '::'"),
        ("C05", "def f(s, sep, n):\n    return '+'.join(s.split(sep, n))", "'k1=v1=v2=v3', '=', 2"),
        ("C06", "def f(text):\n    parts = text.split()\n    return '-'.join(parts[1::2])", "'  one   two\\tthree\\nfour  five  '"),
        ("C07", "def f(s, a, b, cnt):\n    return s.replace(a, b, cnt).replace(b, a, 1)", "'banana bandana', 'an', 'XX', 2"),
        ("C08", "def f(seq, sep):\n    out = ['[' + chunk + ']' for chunk in seq.rsplit(sep, 1)]\n    return ','.join(reversed(out))", "'a++b++c++d', '++'"),
        ("C09", "def f(s, k):\n    a, b, c = s.partition('->')\n    return c.rsplit(':', k) if b else [a]", "'src->dir:sub:file', 1"),
        ("C10", "def f(s):\n    rows = s.splitlines()\n    return [r.strip(',') for r in rows if r]", "'a,\\n\\nb,c,\\nd'"),
        ("C11", "def f(s, sep):\n    return s.rsplit(sep, maxsplit=0)", "'p/q/r', '/'"),
        ("C12", "def f(a, b):\n    left, _, right = a.rpartition(b)\n    return left + '::' + right[::-1]", "'top.mid.end', '.'"),
        ("C13", "def f(text, old, new):\n    tokens = text.split(old)\n    return new.join(tokens[:-1]) + ':' + tokens[-1]", "'10..20..30', '..', '--'"),
        ("C14", "def f(s, p):\n    if p in s:\n        x, y, z = s.partition(p)\n        return z + y + x\n    return s", "'abc##def##ghi', '##'"),
        ("C15", "def f(s):\n    return '.'.join(sorted(set(s.split(','))))", "'red,blue,red,green,blue'"),
        ("C16", "def f(a, b):\n    res = []\n    for tok in a.split(b):\n        res.append(tok or 'NIL')\n    return res", "'##ab##c#', '#'"),

        # --- Group B: Case, strip, affix, startswith/endswith (14) ---
        ("C17", "def f(s):\n    return s.title() if not s.istitle() else s.swapcase()", "'2fast-car_lane 9lives'"),
        ("C18", "def f(s):\n    return s.title().replace('_', '-')", "'userID_v2_test-case'"),
        ("C19", "def f(s, chs):\n    return s.strip(chs)", "'xxxyabxybaayxx', 'xy'"),
        ("C20", "def f(s, chs):\n    return s.lstrip(chs).rstrip(chs[::-1])", "'--++core++--', '-+'"),
        ("C21", "def f(s, pre):\n    if s.startswith(pre):\n        return s[len(pre):]\n    return s", "'prefix_data', 'pre'"),
        ("C22", "def f(a, b):\n    if b.endswith(a):\n        return b[:-len(a)] if len(a) > 0 else b\n    return b.upper()", "'ion', 'station'"),
        ("C23", "def f(a, b):\n    if b.endswith(a):\n        return b[:-len(a)]\n    return b + '!'", "'ta', 'stamina'"),
        ("C24", "def f(text):\n    words = text.split()\n    return ' '.join(w.capitalize() if i % 2 == 0 else w.swapcase() for i, w in enumerate(words))", "'hello WORLD pyTHON'"),
        ("C25", "def f(s):\n    return (s.removeprefix('re-'), s.removesuffix('.tar.gz'))", "'re-re-archive.tar.gz'"),
        ("C26", "def f(s, cut):\n    return s.rstrip(cut).lower()", "'build7788', '789'"),
        ("C27", "def f(line):\n    return ''.join(c.swapcase() if i % 2 else c for i, c in enumerate(line))", "'AbCdE12fG'"),
        ("C28", "def f(s):\n    out = []\n    for ch in s:\n        out.append(ch.upper() if ch.islower() else ch.lower())\n    return ''.join(out)", "'Py3.12_Ok!'"),
        ("C29", "def f(s, t):\n    return s.startswith(t, 2, 7)", "'xxhello_world', ('he', 'llo')"),
        ("C30", "def f(s):\n    return [w for w in s.split('-') if w.istitle()]", "'Foo-bar-Baz-Qux9-AbC'"),

        # --- Group C: In-place list mutations & aliasing (14) ---
        ("C31", "def f(items, step_k):\n    arr = list(items)\n    out = []\n    while len(arr) > 1:\n        out.append(arr.pop(step_k % len(arr)))\n    return (out, arr[0])", "['m1', 'p2', 'q3', 'r4', 't5'], 2"),
        ("C32", "def f(word):\n    chars_lst = list(word)\n    for pos in range(len(chars_lst)):\n        if chars_lst[pos] != '-':\n            chars_lst.insert(pos, '-')\n            break\n    return ''.join(chars_lst)", "'code'"),
        ("C33", "def f(word):\n    buf_chars = list(word)\n    cursor = 0\n    while cursor < len(buf_chars):\n        if buf_chars[cursor] != '.':\n            buf_chars.insert(cursor, '.')\n            cursor += 2\n        else:\n            cursor += 1\n    return ''.join(buf_chars)", "'kmp'"),
        ("C34", "def f(nums):\n    dup_copy = nums[:]\n    for val in nums:\n        if val % 2 == 0 and val in dup_copy:\n            dup_copy.remove(val)\n    return dup_copy", "[24, 17, 24, 31, 17, 45]"),
        ("C35", "def f(seq):\n    buf = list(seq)\n    for ch in buf:\n        if ch.islower():\n            buf.remove(ch)\n    return ''.join(buf)", "'aBcDeFg'"),
        ("C36", "def f(xs):\n    a = xs\n    b = a[:]\n    a.append(a.pop(0))\n    b.reverse()\n    return (a, b)", "[11, 23, 37]"),
        ("C37", "def f(nums):\n    deque_out = []\n    for slot, elem in enumerate(nums):\n        if slot % 2 != 0:\n            deque_out.append(elem)\n        else:\n            deque_out.insert(0, elem)\n    return deque_out", "[14, 27, 8, 41, 19, 33]"),
        ("C38", "def f(xs, m):\n    d = {}\n    for v in xs:\n        if v in d:\n            d[v].append(xs.index(v))\n        else:\n            d[v] = [v + m]\n    return d", "[14, 27, 14, 39, 27], 1"),
        ("C39", "def f(arr_vals):\n    sz = len(arr_vals)\n    for rev_idx in reversed(range(sz)):\n        if arr_vals[rev_idx] < 0:\n            arr_vals.pop(rev_idx)\n    return arr_vals", "[13, -11, 25, -22, -44, 17]"),
        ("C40", "def f(pairs):\n    buckets = [0, 5, 0, 1]\n    for slot_id, delta in pairs:\n        buckets[slot_id] += delta\n    return buckets", "[(1, 15), (-1, 13), (1, 12), (0, 14)]"),
        ("C41", "def f(seq_in):\n    copied = list(seq_in)\n    del copied[1::2]\n    copied.extend(seq_in[-2:])\n    return copied", "[15, 29, 43, 57, 71]"),
        ("C42", "def f(a, b):\n    res = a.copy()\n    for x in b:\n        if x in res:\n            res.remove(x)\n        else:\n            res.append(x)\n    return res", "[19, 27, 41, 27], [27, 53, 19, 64]"),
        ("C43", "def f(s):\n    stk = []\n    for ch in s:\n        if stk and stk[-1] == ch:\n            stk.pop()\n        else:\n            stk.append(ch)\n    return ''.join(stk)", "'abbacddc'"),
        ("C44", "def f(xs):\n    q = list(xs)\n    acc = []\n    while q:\n        v = q.pop(0)\n        if v > 5:\n            q.append(v // 2)\n        acc.append(v)\n    return acc", "[18, 3, 11]"),

        # --- Group D: Slicing / indexing / zip / enumerate (12) ---
        ("C45", "def f(s):\n    return s[-1:-6:-2] + '|' + s[1:5:2]", "'abcdefghij'"),
        ("C46", "def f(xs):\n    return [a + b for a, b in zip(xs, xs[::-1])]", "[11, 24, 17, 32]"),
        ("C47", "def f(s, step):\n    return s[::step][::-1]", "'0123456789', 3"),
        ("C48", "def f(arr):\n    half = len(arr) // 2\n    return arr[half:][::-1] + arr[:half]", "[15, 26, 37, 48, 59]"),
        ("C49", "def f(src_txt):\n    picked = []\n    for pos, sym in enumerate(src_txt):\n        if (pos + 1) % 3 == 0:\n            picked.append(sym.upper())\n    return ''.join(picked)", "'mpqrstuvwxy'"),
        ("C50", "def f(seq_a, seq_b):\n    return [left_v * right_v for left_v, right_v in zip(seq_a[1:], seq_b[:-1])]", "[19, 31, 44, 29], [14, 27, 38, 52]"),
        ("C51", "def f(grid):\n    return [grid[r_i][len(grid) - 1 - r_i] for r_i in range(len(grid))]", "[[13, 28, 42], [17, 31, 46], [52, 64, 79]]"),
        ("C52", "def f(s, k):\n    k = k % len(s)\n    return s[-k:] + s[:-k]", "'pqrstu', 8"),
        ("C53", "def f(xs):\n    return [xs[i] - xs[i - 1] for i in range(1, len(xs))]", "[14, 29, 16, 45]"),
        ("C54", "def f(s):\n    return s[10:2:-2]", "'mnopqrstuvwxyz'"),
        ("C55", "def f(vals):\n    pairs = list(enumerate(vals, start=1))\n    return [idx_n * item_v for idx_n, item_v in pairs if item_v % 2 == 1]", "[13, 24, 17, 28, 15]"),
        ("C56", "def f(s):\n    a = s[:3]\n    b = s[3:]\n    return ''.join(x + y for x, y in zip(a, b)) + b[len(a):]", "'AB12345'"),

        # --- Group E: Dict / set / comprehension / sorting (14) ---
        ("C57", "def f(pairs):\n    d = {}\n    for k, v in pairs:\n        d.setdefault(k, []).append(v)\n    return {k: sum(vs) for k, vs in sorted(d.items())}", "[('b', 13), ('a', 15), ('b', 17), ('c', 12), ('a', -11)]"),
        ("C58", "def f(words):\n    return sorted(words, key=lambda w: (-len(w), w))", "['pear', 'fig', 'apple', 'plum', 'kiwi']"),
        ("C59", "def f(s):\n    cnt = {}\n    for ch in s:\n        cnt[ch] = cnt.get(ch, 0) + 1\n    return ''.join(sorted(k for k, v in cnt.items() if v == 1))", "'engineering'"),
        ("C60", "def f(a, b):\n    sa, sb = set(a), set(b)\n    return sorted((sa ^ sb) - {10})", "[10, 11, 22, 33, 44], [22, 44, 55, 66]"),
        ("C61", "def f(d, keys):\n    total = 0\n    for k in keys:\n        total += d.pop(k, -1)\n    return (total, len(d))", "{'a': 14, 'b': 19, 'c': 12}, ['a', 'x', 'c', 'a']"),
        ("C62", "def f(nums, div):\n    groups = {0: [], 1: [], 2: []}\n    for val_n in nums:\n        groups[val_n % div].append(val_n)\n    return [len(groups[g_i]) for g_i in range(div)]", "[13, 25, 16, 38, 29, 40, 54], 3"),
        ("C63", "def f(n):\n    x = 1\n    for i in range(1, n + 1):\n        if i % 3 == 0:\n            continue\n        if i == 7:\n            break\n        x = x * 2 + (i % 2)\n    return x", "8"),
        ("C64", "def f(xs):\n    for x in xs:\n        if x < 0:\n            return 'neg'\n    else:\n        return sum(xs)", "[12, 25, 18, 11]"),
        ("C65", "def f(mapping):\n    flipped = {}\n    for mk, mv in mapping.items():\n        flipped[mv] = mk\n    return sorted(flipped.items())", "{'p1': 11, 'q2': 22, 'r3': 11, 's4': 33}"),
        ("C66", "def f(nums):\n    mask = 0\n    for n in nums:\n        mask ^= (1 << n)\n    return [i for i in range(6) if (mask >> i) & 1]", "[1, 3, 1, 4, 3, 5]"),
        ("C67", "def f(items, th):\n    return {k: v * 2 for k, v in items.items() if v >= th}", "{'a': 12, 'b': 25, 'c': 14, 'd': 11}, 14"),
        ("C68", "def f(xs):\n    seen = set()\n    dup = []\n    for x in xs:\n        if x in seen:\n            dup.append(x)\n        seen.add(x)\n    return (len(seen), dup)", "[13, 11, 24, 11, 35, 19, 22, 46, 35]"),
        ("C69", "def f(tbl):\n    return [[r_vec[col_j] for r_vec in tbl] for col_j in range(len(tbl[0]))]", "[[12, 24, 36], [41, 53, 65]]"),
        ("C70", "def f(s):\n    return [int(x) for x in s.replace(',', ' ').split() if x.lstrip('-').isdigit()]", "'12, -5, foo, 0, -99, 3a'"),

        # --- Group F: Mixed multi-step algorithms (10) ---
        ("C71", "def f(s):\n    out = []\n    cnt = 1\n    for i in range(1, len(s) + 1):\n        if i < len(s) and s[i] == s[i - 1]:\n            cnt += 1\n        else:\n            out.append(f'{s[i-1]}{cnt}')\n            cnt = 1\n    return ''.join(out)", "'aaabccdddda'"),
        ("C72", "def f(s):\n    bal = 0\n    mx = 0\n    for ch in s:\n        bal += 1 if ch == '(' else (-1 if ch == ')' else 0)\n        if bal > mx:\n            mx = bal\n        if bal < 0:\n            return -1\n    return mx if bal == 0 else -2", "'((a)(b(c)))()'"),
        ("C73", "def f(src_word):\n    vowel_set = set('aeiou')\n    letters = list(src_word)\n    lo, hi = 0, len(letters) - 1\n    while lo < hi:\n        if letters[lo] not in vowel_set:\n            lo += 1\n        elif letters[hi] not in vowel_set:\n            hi -= 1\n        else:\n            letters[lo], letters[hi] = letters[hi], letters[lo]\n            lo += 1\n            hi -= 1\n    return ''.join(letters)", "'computer'"),
        ("C74", "def f(nums, k):\n    ans = []\n    cur = sum(nums[:k])\n    ans.append(cur)\n    for i in range(k, len(nums)):\n        cur += nums[i] - nums[i - k]\n        ans.append(cur)\n    return max(ans)", "[13, -11, 24, 12, 25, -12], 3"),
        ("C75", "def f(code, data):\n    val = 0\n    for op in code:\n        if op == '+': val += 3\n        elif op == '-': val -= 2\n        elif op == '*': val *= data\n        elif op == '^': val ^= 5\n    return val", "'++*-^', 4"),
        ("C76", "def f(s):\n    parts = s.split('.')\n    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 and (p == '0' or not p.startswith('0')) for p in parts)", "'192.168.0.01'"),
        ("C77", "def f(nums_in):\n    f0, f1 = 0, 1\n    result_vals = []\n    for item in nums_in:\n        result_vals.append(f0 + item)\n        f0, f1 = f1, f0 + f1\n    return result_vals", "[15, 25, 35, 45, 55]"),
        ("C78", "def f(mat2):\n    acc_sum = 0\n    for ri, row_vec in enumerate(mat2):\n        for ci, cell in enumerate(row_vec):\n            if (ri + ci) % 2 == 0:\n                acc_sum += cell\n    return acc_sum", "[[12, 23, 31], [15, 24, 36], [17, 28, 39]]"),
        ("C79", "def f(s, shift):\n    out = []\n    for ch in s:\n        if 'a' <= ch <= 'z':\n            out.append(chr((ord(ch) - 97 + shift) % 26 + 97))\n        else:\n            out.append(ch)\n    return ''.join(out)", "'xyz-12!', 4"),
        ("C80", "def f(arr_n):\n    pivots = []\n    for idx_k in range(len(arr_n)):\n        l_sum = sum(arr_n[:idx_k])\n        r_sum = sum(arr_n[idx_k+1:])\n        if l_sum == r_sum:\n            pivots.append(idx_k)\n    return pivots", "[11, 27, 13, 26, 25, 26]"),
    ]
    out = []
    for cid, code, call_args in cases:
        val = exec_func(code, call_args)
        out.append({
            "id": f"code_v7_{cid}",
            "domain": "code_trace",
            "code": code,
            "input": call_args,
            "expected_repr": repr(val),
            "q": fmt_code_prompt(code, call_args),
        })
    assert len(out) == 80, f"Expected 80 Track C cases, got {len(out)}"
    return out


def to_base(n: int, b: int) -> str:
    if n == 0:
        return "0"
    digits = []
    while n > 0:
        digits.append(str(n % b))
        n //= b
    return "".join(reversed(digits))


def build_track_m() -> list[dict]:
    rng = random.Random(20261214)
    problems = []

    def add_m(sub: str, prob_txt: str, ans_str: str):
        pid = f"math_v7_M{len(problems) + 1:02d}"
        q = f"{prob_txt.strip()}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
        problems.append({"id": pid, "domain": sub, "q": q, "expected_ans": str(ans_str)})

    # 1. Modular arithmetic, bases & CRT (9)
    for m1, m2 in [(7, 11), (9, 13), (8, 15)]:
        r1 = rng.randint(1, m1 - 1)
        r2 = rng.randint(1, m2 - 1)
        lo = rng.randint(250, 500)
        x = next(v for v in range(lo + 1, lo + m1 * m2 + 5) if v % m1 == r1 and v % m2 == r2)
        add_m("number_theory",
              f"Find the smallest positive integer $n > {lo}$ that leaves a remainder of ${r1}$ when divided by ${m1}$ and a remainder of ${r2}$ when divided by ${m2}$.",
              str(x))
    for b, a_val, b_val in [(5, 139, 87), (7, 294, 165), (6, 211, 149)]:
        sa, sb = to_base(a_val, b), to_base(b_val, b)
        ssum = to_base(a_val + b_val, b)
        add_m("number_theory",
              f"Compute the sum ${sa}_{{{b}}} + {sb}_{{{b}}}$ and express your answer in base ${b}$ (written with subscript $_{b}$, e.g. $123_{{{b}}}$).",
              f"{ssum}_{b}")
    for base, exp, mod in [(7, 2026, 13), (11, 175, 17), (3, 199, 100)]:
        add_m("number_theory",
              f"What is the remainder when ${base}^{{{exp}}}$ is divided by ${mod}$?",
              str(pow(base, exp, mod)))

    # 2. Arithmetic sums & off-by-one boundaries (7)
    for d, lo, hi in [(9, 150, 350), (11, 200, 500), (6, 101, 251), (13, 300, 700)]:
        terms = [x for x in range(lo + 1, hi) if x % d == 0]
        add_m("algebra",
              f"What is the sum of all positive integers strictly between ${lo}$ and ${hi}$ that are divisible by ${d}$?",
              str(sum(terms)))
    for a1, diff, n in [(7, 5, 24), (11, -3, 25), (4, 9, 20)]:
        s = n * (2 * a1 + (n - 1) * diff) // 2
        last = a1 + (n - 1) * diff
        add_m("algebra",
              f"An arithmetic sequence starts at ${a1}$, ends at ${last}$, and has common difference ${diff}$. What is the sum of all terms in this sequence?",
              str(s))

    # 3. Polynomial / Vieta / Extraneous Roots / Matrix (12)
    for r1, r2 in [(3, -5), (7, -2), (-4, 9)]:
        B = -(r1 + r2)
        C = r1 * r2
        add_m("algebra",
              f"Let $p$ and $q$ be the roots of $x^2 + ({B})x + ({C}) = 0$. Compute $p^3 + q^3$.",
              str(r1**3 + r2**3))
    for a1, b1, a2, b2 in [(2, 3, -1, 5), (-2, 4, 3, 2), (1, 2, -2, 3)]:
        c3 = a1 + a2
        c2 = b1 + b2 + a1 * a2
        c1 = a1 * b2 + a2 * b1
        c0 = b1 * b2
        val_at_m1 = (1 - a1 + b1) * (1 - a2 + b2)
        add_m("algebra",
              f"Evaluate the polynomial $P(x) = x^4 + ({c3})x^3 + ({c2})x^2 + ({c1})x + ({c0})$ at $x = -1$.",
              str(val_at_m1))
    for k, x_int in [(6, 2), (10, 3), (5, 2)]:
        B = 4 + k
        x_valid = B + x_int + 1
        A = (x_valid - B) ** 2 - x_valid
        add_m("algebra",
              f"Find the sum of all real solutions $x$ to the equation $\\sqrt{{x + {A}}} = x - {B}$.",
              str(x_valid))
    for e1, e2, e3 in [(14, 21, 32), (17, 25, 34), (19, 28, 37)]:
        def mat_pow(pw):
            r = pw % 4
            if r == 0:
                return [[1, 0], [0, 1]]
            if r == 1:
                return [[2, -5], [1, -2]]
            if r == 2:
                return [[-1, 0], [0, -1]]
            return [[-2, 5], [-1, 2]]
        m1, m2, m3 = mat_pow(e1), mat_pow(e2), mat_pow(e3)
        tr = m1[0][0] + m1[1][1] + m2[0][0] + m2[1][1] + m3[0][0] + m3[1][1]
        add_m("precalculus",
              f"Let $\\mathbf{{M}} = \\begin{{pmatrix}} 2 & -5 \\\\ 1 & -2 \\end{{pmatrix}}$. Compute the trace (sum of diagonal entries) of $\\mathbf{{M}}^{{{e1}}} + \\mathbf{{M}}^{{{e2}}} + \\mathbf{{M}}^{{{e3}}}$.",
              str(tr))

    # 4. Counting & Probability (9)
    for n, k in [(9, 3), (10, 4), (8, 3)]:
        add_m("counting_prob",
              f"How many ways are there to choose ${k}$ integers from $\\{{1, 2, \\dots, {n}\\}}$ such that no two chosen integers are consecutive?",
              str(math.comb(n - k + 1, k)))
    for limit, p1, p2 in [(120, 3, 5), (210, 4, 7), (180, 5, 6)]:
        ans = sum(1 for i in range(1, limit + 1) if i % p1 == 0 or i % p2 == 0)
        add_m("counting_prob",
              f"How many positive integers less than or equal to ${limit}$ are divisible by ${p1}$ or ${p2}$?",
              str(ans))
    for r, b in [(4, 6), (5, 7), (3, 5)]:
        num = r * (r - 1) + b * (b - 1)
        den = (r + b) * (r + b - 1)
        fr = Fraction(num, den)
        add_m("counting_prob",
              f"An urn contains ${r}$ red balls and ${b}$ blue balls. Two balls are drawn at random without replacement. What is the probability that both balls have the same color? Express your answer as a reduced fraction $\\frac{{p}}{{q}}$.",
              f"\\frac{{{fr.numerator}}}{{{fr.denominator}}}")

    # 5. Geometry (7)
    for pts in [((1, 2), (7, 4), (3, 9)), ((0, 1), (8, 3), (4, 10)), ((-2, 1), (6, 5), (2, -3))]:
        (x1, y1), (x2, y2), (x3, y3) = pts
        twice_area = abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        area_fr = Fraction(twice_area, 2)
        ans = str(area_fr.numerator) if area_fr.denominator == 1 else f"\\frac{{{area_fr.numerator}}}{{{area_fr.denominator}}}"
        add_m("geometry",
              f"Find the area of the triangle with vertices at $({x1},{y1})$, $({x2},{y2})$, and $({x3},{y3})$.",
              ans)
    for a, b, h in [(8, 14, 9), (11, 19, 12)]:
        area = Fraction((a + b) * h, 2)
        ans = str(area.numerator) if area.denominator == 1 else f"\\frac{{{area.numerator}}}{{{area.denominator}}}"
        add_m("geometry",
              f"A trapezoid has parallel bases of lengths ${a}$ and ${b}$, and height ${h}$. Compute the area of the trapezoid.",
              ans)
    for x0, y0 in [(3, -4), (-5, 12)]:
        dsq = (y0 - 1) ** 2 + (x0 - 1) ** 2
        add_m("geometry",
              f"The point $P({x0}, {y0})$ is reflected across the line $y = x$ to obtain point $Q$. Find the square of the distance from $Q$ to $(1, 1)$.",
              str(dsq))

    # 6. Multi-step GSM8K-style Word Problems (11)
    add_m("word_prob",
          "A standard eight-sided die numbered 1 to 8 is rolled once per trial. Event A is rolling a number strictly greater than 5. Event B is rolling a multiple of 4. How much more likely, expressed as a percentage increase over Event B, is Event A than Event B?",
          "50")
    add_m("word_prob",
          "A spinner has 10 equal sectors numbered 1 through 10. Winning prize X requires spinning a number at most 6, while winning prize Y requires spinning a prime number. How many percent more likely is winning prize X than winning prize Y?",
          "50")
    add_m("word_prob",
          "A bakery prepares 45 trays of pastries. Mixing the dough for each tray takes 80 seconds, and shaping takes 40 seconds. In total, how many minutes does it take to prepare all 45 trays?",
          "90")
    add_m("word_prob",
          "A packaging line seals 72 boxes. Inspecting one box takes 35 seconds and labeling takes 25 seconds. How many minutes in total does inspecting and labeling all 72 boxes require?",
          "72")
    add_m("word_prob",
          "Elena sells a commercial property for $600,000. She pays an escrow fee equal to 2% of the sale price, a broker commission equal to 6% of the sale price, and $320,000 to pay off the remaining mortgage. How many dollars in net proceeds does Elena keep?",
          "232000")
    add_m("word_prob",
          "A clinic treats 360 patients per day, averaging 20 minutes per visit. The clinic pays specialists $180 per hour of treatment time and bills insurers $240 per hour. What is the clinic's daily net margin in dollars?",
          "7200")
    add_m("word_prob",
          "Coach Lin computes each swimmer's meet average by dropping the single lowest score among 6 events. Maya has already scored 74, 86, 90, 94, and 88 in her first 5 events. What score must Maya earn in her 6th event so that her average after dropping the lowest score is exactly 90?",
          "92")
    add_m("word_prob",
          "In a physics seminar with 6 quizzes, the lowest quiz score is dropped. Owen's first 5 quiz scores are 68, 82, 85, 91, and 87. What score on the 6th quiz gives him a 5-quiz average of 88 after the lowest score is dropped?",
          "95")
    add_m("word_prob",
          "A warehouse starts Monday with 240 crates. On Tuesday morning 1/3 of the crates are shipped out, and on Tuesday afternoon 50 new crates arrive. On Wednesday, half of all crates currently in the warehouse are shipped out. How many crates remain at the end of Wednesday?",
          "105")
    add_m("word_prob",
          "Nora buys 18 notebooks at $4 each and 12 binders at $7 each. She receives a 15% storewide discount on the subtotal, and then pays 10% sales tax on the discounted amount. How many dollars and cents (as a decimal) does Nora pay in total?",
          "145.86")
    add_m("word_prob",
          "A cyclist rides uphill at 12 km/h for 36 km and then returns along the exact same 36 km route downhill at 36 km/h. What is the cyclist's average speed in km/h for the entire round trip?",
          "18")

    assert len(problems) == 55, f"Expected 55 Track M problems, got {len(problems)}"
    return problems


def audit_prompts(items: list[dict], forbid: dict, label: str) -> list[dict]:
    tok = load_qwen4_tokenizer(HF_DIR)
    clean = []
    dropped = 0
    for it in items:
        ids = tok.encode(it["q"], add_special_tokens=False)
        if (ngrams(ids, 12) & forbid["ng12"]) or (ngrams(ids, 16) & forbid["ng16"]):
            dropped += 1
            continue
        clean.append(it)
    print(f"[audit {label}] total={len(items)} clean={len(clean)} dropped_leak={dropped}")
    assert dropped == 0, f"{label} had {dropped} unexpected leak collisions!"
    return clean


if __name__ == "__main__":
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)
    track_c = audit_prompts(build_track_c(), forbid, "TrackC_code")
    track_m = audit_prompts(build_track_m(), forbid, "TrackM_math")
    with open(f"{V7_DIR}/v7_prompts_code.jsonl", "w", encoding="utf-8") as f:
        for r in track_c:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{V7_DIR}/v7_prompts_math.jsonl", "w", encoding="utf-8") as f:
        for r in track_m:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(track_c)} code prompts and {len(track_m)} math prompts.")
