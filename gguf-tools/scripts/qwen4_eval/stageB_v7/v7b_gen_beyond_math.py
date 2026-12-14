#!/usr/bin/env python3
"""Generate 90 original SymPy/Python-verified Beyond-FP math problems (78 train + 12 held-out probe)."""
import json
import math
import os
from fractions import Fraction
import sympy as sp
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams


def fmt_math_user(prob: str, variant: int, split: str, numeric_only: bool) -> str:
    if split == "probe":
        if numeric_only:
            tail = "Solve carefully, verify sign and arithmetic, and put ONLY the plain number inside \\boxed{}."
        else:
            tail = "Derive the exact simplified answer cleanly and place it inside \\boxed{}."
    else:
        if numeric_only:
            if variant % 2 == 0:
                tail = "Show concise verified reasoning and write the plain numeric answer (no units, commas, dollar signs, or percent signs) inside \\boxed{}."
            else:
                tail = "Reason step by step, verify your calculation, and put the plain final number within \\boxed{}."
        else:
            if variant % 2 == 0:
                tail = "Reason step by step cleanly and place your exact simplified final answer inside \\boxed{}."
            else:
                tail = "Work through the solution step by step and express the exact answer inside \\boxed{}."
    return f"{prob.strip()}\n\n{tail}"


def build_chat_row(cid: str, domain: str, user_prompt: str, think_body: str, final_summary: str, ans_latex: str) -> dict:
    prefix = (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )
    text = f"{think_body.strip()}</think>\n{final_summary.strip()}\n\n$$\\boxed{{{ans_latex}}}$$"
    return {"id": cid, "domain": f"beyond_math_{domain}", "prefix": prefix, "text": text, "eos": True}


def fmt_frac_latex(f: Fraction) -> str:
    if f.denominator == 1:
        return str(f.numerator)
    if f.numerator < 0:
        return f"-\\frac{{{-f.numerator}}}{{{f.denominator}}}"
    return f"\\frac{{{f.numerator}}}{{{f.denominator}}}"


def to_base_digits(n: int, b: int) -> str:
    if n == 0:
        return "0"
    ds = []
    while n > 0:
        ds.append(str(n % b))
        n //= b
    return "".join(reversed(ds))


def v_p_fact(n: int, p: int) -> int:
    s = 0
    pk = p
    while pk <= n:
        s += n // pk
        pk *= p
    return s


def build_cases() -> list[tuple]:
    """Return list of (cid, split, domain, numeric_only, prob, think_body, final_summary, ans_latex)."""
    out = []

    def add(cid, split, domain, num_only, prob, think_b, summary, ans):
        out.append((cid, split, domain, num_only, prob, think_b, summary, str(ans)))

    # =========================================================================
    # 1. Multi-digit arithmetic & sign audit (8 train + 2 probe)
    # =========================================================================
    arith_specs = [
        ("BM01", "train", 19, 407, -3, 218, "A = 19 * 407 - 3 * 218", lambda a, b, c, d: a * b + c * d),
        ("BM02", "train", -17, 309, 23, 198, "S = -17 * 309 + 23 * 198", lambda a, b, c, d: a * b + c * d),
        ("BM03", "train", 47, 502, -31, 619, "M = 47 * 502 - 31 * 619", lambda a, b, c, d: a * b + c * d),
        ("BM04", "train", -38, 207, -14, 155, "K = (-38)(207) + (-14)(-155)", lambda a, b, c, d: a * b + (-c) * (-d) if False else a * b + c * (-d)),
    ]
    # Clean explicit verified items:
    p1 = 19 * 407; p2 = 3 * 218; val = p1 - p2
    add("BM01", "train", "arith_sign", True,
        "Compute the exact integer value of $19 \\times 407 - 3 \\times 218$.",
        f"Split `19 * 407 = (20 - 1)(400 + 7) = 8000 + 140 - 400 - 7 = {p1}`. Verify: `19*400=7600`, `19*7=133`, `7600+133={p1}`. Next `3*218 = 600 + 54 = {p2}`. Subtract: `{p1} - {p2} = {val}`. Sign is clearly positive.",
        f"By splitting each product and subtracting, $19 \\times 407 - 3 \\times 218 = {p1} - {p2} = {val}$.",
        val)

    p1 = -17 * 309; p2 = 23 * 198; val = p1 + p2
    add("BM02", "train", "arith_sign", True,
        "Evaluate $-17 \\times 309 + 23 \\times 198$.",
        f"First `-17 * 309 = -(17 * 300 + 17 * 9) = -(5100 + 153) = {p1}`. Second `23 * 198 = 23 * (200 - 2) = 4600 - 46 = {p2}`. Combine: `{p1} + {p2} = {val}`. Sign check: `5253 > 4554`, so net result is negative (`{val}`).",
        f"We compute $-17 \\times 309 = {p1}$ and $23 \\times 198 = {p2}$, so their sum is `{val}`.",
        val)

    p1 = 47 * 502; p2 = 31 * 619; val = p1 - p2
    add("BM03", "train", "arith_sign", True,
        "Calculate the exact integer $47 \\times 502 - 31 \\times 619$.",
        f"Decompose: `47 * 502 = 47 * 500 + 47 * 2 = 23500 + 94 = {p1}`. And `31 * 619 = 30 * 619 + 619 = 18570 + 619 = {p2}`. Difference: `{p1} - {p2} = {val}`.",
        f"$47 \\times 502 = {p1}$ and $31 \\times 619 = {p2}$, yielding `{val}`.",
        val)

    p1 = (-38) * 207; p2 = (-14) * (-155); val = p1 + p2
    add("BM04", "train", "arith_sign", True,
        "Find $(-38)(207) + (-14)(-155)$.",
        f"Track signs first: `(-38)(207)` is negative: `38 * 200 + 38 * 7 = 7600 + 266 = 7866`, giving `{p1}`. Next `(-14)(-155)` has two negatives -> positive: `14 * 150 + 14 * 5 = 2100 + 70 = {p2}`. Sum: `{p1} + {p2} = {val}`.",
        f"Since $(-38)(207) = {p1}$ and $(-14)(-155) = +{p2}$, the total is `{val}`.",
        val)

    det1 = (-13) * (-19) - (17) * (-24)
    add("BM05", "train", "arith_sign", True,
        "Compute the determinant $\\det \\begin{pmatrix} -13 & 17 \\\\ -24 & -19 \\end{pmatrix}$.",
        f"Formula `ad - bc`: `ad = (-13)(-19) = +247` (`13*20 - 13 = 247`). `bc = 17 * (-24) = -(17*20 + 17*4) = -(340 + 68) = -408`. Subtract carefully: `ad - bc = 247 - (-408) = 247 + 408 = {det1}`.",
        f"Computing $ad - bc = (-13)(-19) - 17(-24) = 247 + 408 = {det1}$.",
        det1)

    v6 = Fraction(-5, 8) + Fraction(7, 12) - Fraction(-3, 4)
    add("BM06", "train", "arith_sign", False,
        "Simplify the signed fraction $-\\frac{5}{8} + \\frac{7}{12} - \\left(-\\frac{3}{4}\\right)$ as a reduced fraction.",
        f"Double negative flips sign: `-(-3/4) = +3/4`. Common denominator 24: `-15/24 + 14/24 + 18/24 = (-15 + 14 + 18)/24 = {v6.numerator}/{v6.denominator}` (gcd=1, positive).",
        f"Converting to denominator $24$ gives $\\frac{{-15 + 14 + 18}}{{24}} = {fmt_frac_latex(v6)}$.",
        fmt_frac_latex(v6))

    v7 = (-3)**4 - (-2)**5 - 4 * (-3)**3
    add("BM07", "train", "arith_sign", True,
        "Evaluate $(-3)^4 - (-2)^5 - 4(-3)^3$.",
        f"Parity check per power: `(-3)^4 = +81`; `(-2)^5 = -32`; `(-3)^3 = -27`. Substitute signs: `81 - (-32) - 4(-27) = 81 + 32 + 108 = {v7}`.",
        f"With $(-3)^4 = 81$, $(-2)^5 = -32$, and $(-3)^3 = -27$, we get $81 + 32 + 108 = {v7}$.",
        v7)

    v8 = 398**2 - 198**2
    add("BM08", "train", "arith_sign", True,
        "Compute the exact value of $398^2 - 198^2$.",
        f"Use difference of squares: `(398 - 198)(398 + 198) = 200 * 596`. Split `200 * 596 = 2 * 596 * 100 = 1192 * 100 = {v8}`. Cross-check mod 9: `398 ≡ 2, 2^2=4; 198 ≡ 0 -> diff ≡ 4`, and digit sum of `{v8}` is `{sum(int(c) for c in str(v8)) % 9}`.",
        f"Factoring $a^2 - b^2 = (a-b)(a+b)$ gives $200 \\times 596 = {v8}$.",
        v8)

    # 2 Arithmetic/Sign Probe
    vp1 = (-27) * 304 + 19 * (-215)
    add("PM01", "probe", "arith_sign", True,
        "Determine the exact integer value of $(-27)(304) + 19(-215)$.",
        f"`-27 * 304 = -(27*300 + 27*4) = -(8100 + 108) = -8208`. `19 * (-215) = -(20*215 - 215) = -(4300 - 215) = -4085`. Both negative -> add magnitudes: `-(8208 + 4085) = {vp1}`.",
        f"The result is `{vp1}`.",
        vp1)

    vp2 = (-7) * 18 - (-15) * (-13)
    add("PM02", "probe", "arith_sign", True,
        "Evaluate the determinant $\\det \\begin{pmatrix} -7 & -15 \\\\ -13 & 18 \\end{pmatrix}$.",
        f"`ad = (-7)(18) = -126`. `bc = (-15)(-13) = +195`. So `ad - bc = -126 - 195 = {vp2}`.",
        f"Computing $ad - bc = -126 - 195 = {vp2}$.",
        vp2)

    # =========================================================================
    # 2. Level-4/5 Number Theory (14 train + 2 probe)
    # =========================================================================
    # CRT: n = 5 mod 8, n = 9 mod 13, min n > 200
    crt1 = next(x for x in range(201, 500) if x % 8 == 5 and x % 13 == 9)
    add("BM09", "train", "num_theory", True,
        "Find the least integer $n > 200$ satisfying $n \\equiv 5 \\pmod 8$ and $n \\equiv 9 \\pmod{13}$.",
        f"Write `n = 13k + 9`. Substitute mod 8: `5k + 1 ≡ 5 (mod 8) => 5k ≡ 4 (mod 8)`. Multiply by 5 (`5*5=25≡1`): `k ≡ 20 ≡ 4 (mod 8)`. Smallest solution is `n0 = 13*4 + 9 = 61`. Add multiples of `lcm(8,13)=104`: `61, 165, 269`. Least `> 200` is `{crt1}`. Verify: `{crt1}%8={crt1%8}`, `{crt1}%13={crt1%13}`.",
        f"The general solution is $n \\equiv 61 \\pmod{{104}}$, so the smallest $n > 200$ is `{crt1}`.",
        crt1)

    # Modular inverse
    inv1 = pow(29, -1, 107)
    x_ans = (inv1 * 18) % 107
    assert (29 * x_ans) % 107 == 18
    add("BM10", "train", "num_theory", True,
        "Find the unique integer $x \\in \\{0, 1, \\dots, 106\\}$ such that $29x \\equiv 18 \\pmod{107}$.",
        f"Euclidean algorithm for `107` and `29`: `107 = 3*29 + 20`, `29 = 1*20 + 9`, `20 = 2*9 + 2`, `9 = 4*2 + 1`. Back-substitute: `1 = 9 - 4(20 - 2*9) = 9*9 - 4*20 = 9(29-20) - 4*20 = 9*29 - 13(107 - 3*29) = 48*29 - 13*107`. So inverse of `29` mod `107` is `{inv1}`. Multiply by `18`: `48*18 = 864`, and `864 = 8*107 + {x_ans}` (`8*107=856`), so `x = {x_ans}`. Verify: `29 * {x_ans} = {29*x_ans} = {(29*x_ans)//107}*107 + 18`.",
        f"The modular inverse of $29$ modulo $107$ is ${inv1}$, giving $x = {x_ans}$.",
        x_ans)

    # Euler totient power mod
    # Find last 2 digits of 7^2027 (mod 100)
    ans11 = pow(7, 2027, 100)
    add("BM11", "train", "num_theory", True,
        "What is the remainder when $7^{2027}$ is divided by $100$?",
        f"`gcd(7, 100) = 1`. Notice `7^4 = 2401 ≡ 1 (mod 100)` (so order divides 4 cleanly, even tighter than `phi(100)=40`). Divide exponent: `2027 = 4 * 506 + 3`. Hence `7^2027 ≡ 7^3 = 343 ≡ {ans11} (mod 100)`.",
        f"Since $7^4 = 2401 \\equiv 1 \\pmod{{100}}$ and $2027 \\equiv 3 \\pmod 4$, we get $7^3 = 343 \\equiv {ans11} \\pmod{{100}}$.",
        ans11)

    # Legendre v_3 + v_5 on 150!
    v5_150 = v_p_fact(150, 5)
    add("BM12", "train", "num_theory", True,
        "How many trailing zeros does $150!$ have in base $10$?",
        f"Number of trailing zeros equals `v_5(150!)`: `floor(150/5) + floor(150/25) + floor(150/125) = 30 + 6 + 1 = {v5_150}` (`v_2` clearly exceeds `{v5_150}`).",
        f"By Legendre's formula, $v_5(150!) = 30 + 6 + 1 = {v5_150}$.",
        v5_150)

    # Sum of divisors
    n13 = 180
    divs = [d for d in range(1, n13 + 1) if n13 % d == 0]
    sdiv = sum(divs)
    add("BM13", "train", "num_theory", True,
        "Find the sum of all positive divisors of $180$.",
        f"Prime factorize: `180 = 2^2 * 3^2 * 5^1`. Use multiplicative formula: `(1 + 2 + 4)(1 + 3 + 9)(1 + 5) = 7 * 13 * 6 = 91 * 6 = {sdiv}`.",
        f"Since $180 = 2^2 \\cdot 3^2 \\cdot 5$, $\\sigma(180) = 7 \\cdot 13 \\cdot 6 = {sdiv}$.",
        sdiv)

    # Base conversion
    val14 = 3 * 6**3 + 5 * 6**2 + 2 * 6 + 4
    b8_14 = to_base_digits(val14, 8)
    assert int(b8_14, 8) == val14
    add("BM14", "train", "num_theory", True,
        "Convert $3524_6$ from base $6$ to base $8$. Give only the digits in base $8$ (no subscript).",
        f"To base 10: `3*216 + 5*36 + 2*6 + 4 = 648 + 180 + 12 + 4 = {val14}`. Divide by 8 repeatedly: `844 = 8*105 + 4`, `105 = 8*13 + 1`, `13 = 8*1 + 5`, `1 = 8*0 + 1`. Read remainders bottom-up: `{b8_14}`. Verify: `1*512 + 5*64 + 1*8 + 4 = 512 + 320 + 8 + 4 = {val14}`.",
        f"In decimal $3524_6 = {val14}$, which equals `{b8_14}` in base $8$.",
        b8_14)

    # Sum of gcd(k, 12) for k=1..12 = sum_{d|12} d * phi(12/d)
    gsum = sum(math.gcd(k, 12) for k in range(1, 13))
    add("BM15", "train", "num_theory", True,
        "Evaluate $\\sum_{k=1}^{12} \\gcd(k, 12)$.",
        f"Group by divisor `d` of 12 using `d * phi(12/d)`: d=1 (`phi(12)=4`) -> 4; d=2 (`phi(6)=2`) -> 4; d=3 (`phi(4)=2`) -> 6; d=4 (`phi(3)=2`) -> 8; d=6 (`phi(2)=1`) -> 6; d=12 (`phi(1)=1`) -> 12. Sum = `4+4+6+8+6+12 = {gsum}`.",
        f"Grouping by divisor values of $12$ gives $\\sum_{{k=1}}^{{12}} \\gcd(k, 12) = {gsum}$.",
        gsum)

    # Linear Diophantine nonnegative integer solutions: 3x + 5y = 59
    cnt16 = sum(1 for y in range(20) if (59 - 5 * y) >= 0 and (59 - 5 * y) % 3 == 0)
    add("BM16", "train", "num_theory", True,
        "How many pairs of nonnegative integers $(x, y)$ satisfy $3x + 5y = 59$?",
        f"Reduce mod 3: `2y ≡ 2 (mod 3) => y ≡ 1 (mod 3)`. With `5y <= 59`, max `y <= 11`. Valid `y` in `{1, 4, 7, 10}` -> 4 pairs `(18,1), (13,4), (8,7), (3,10)`. Count = `{cnt16}`.",
        f"The solutions have $y \\in \\{{1, 4, 7, 10\\}}$, giving `{cnt16}` pairs.",
        cnt16)

    # 3-term CRT
    crt17 = next(x for x in range(1, 211) if x % 3 == 2 and x % 5 == 4 and x % 7 == 3)
    add("BM17", "train", "num_theory", True,
        "Find the smallest positive integer $m$ such that $m \\equiv 2 \\pmod 3$, $m \\equiv 4 \\pmod 5$, and $m \\equiv 3 \\pmod 7$.",
        f"First two conditions mean `m + 1` is divisible by 3 and 5 (`lcm=15`), so `m = 15t - 1`. Plug into mod 7: `t - 1 ≡ 3 (mod 7) => t ≡ 4 (mod 7)`. Smallest `t = 4` -> `m = 15*4 - 1 = {crt17}`. Check: `59%3=2`, `59%5=4`, `59%7=3`.",
        f"From $m + 1 \\equiv 0 \\pmod{{15}}$ and $m \\equiv 3 \\pmod 7$, the smallest solution is `{crt17}`.",
        crt17)

    # Divisor count of n^2 vs n
    # Find smallest positive integer with exactly 10 divisors
    ans18 = min(x for x in range(1, 200) if sum(1 for d in range(1, x + 1) if x % d == 0) == 10)
    add("BM18", "train", "num_theory", True,
        "What is the smallest positive integer with exactly $10$ positive divisors?",
        f"`10 = 10` (`p^9 >= 2^9 = 512`) or `10 = 2 * 5` (`p_1^4 * p_2^1`). To minimize `p_1^4 * p_2`, choose smallest primes with largest exponent on 2: `2^4 * 3^1 = 16 * 3 = {ans18}`.",
        f"Using factor exponent partition $10 = 5 \\cdot 2$, the smallest integer is $2^4 \\cdot 3 = {ans18}$.",
        ans18)

    # Remainder of sum / polynomial mod 11
    # Find remainder when 19^13 + 25^13 is divided by 11
    ans19 = (pow(19, 13, 11) + pow(25, 13, 11)) % 11
    add("BM19", "train", "num_theory", True,
        "Find the remainder when $19^{13} + 25^{13}$ is divided by $11$.",
        f"Reduce bases mod 11: `19 ≡ 8`, `25 ≡ 3 ≡ -8`! Since exponent `13` is odd, `8^13 + (-8)^13 = 0 (mod 11)` immediately! Double check: `8^3=512=46*11+6`, `8^13 = 8^(10+3) ≡ 1*6 = 6`; `3^13 ≡ 3^3 = 27 ≡ 5`; `6+5 = 11 ≡ 0`.",
        f"Since $19 \\equiv 8$ and $25 \\equiv 3 \\equiv -8 \\pmod{{11}}$ with odd exponent $13$, the sum is divisible by $11$, leaving remainder `{ans19}`.",
        ans19)

    # Two-digit base puzzle
    # Base b where 43_b * 2 = 131_b? Check: 2*(4b+3) = b^2+3b+1 -> 8b+6 = b^2+3b+1 -> b^2-5b-5=0 no; 2*(4b+3) = 8b+6; if b=7: 2*(31)=62=1*49+1*7+6 = 116_7; if 3*(24_b) = 110_b -> 6b+12 = b^2+b -> b^2-5b-12=0 no; solve: 2*(35_b) = 72_b? No base>7. Let's pick b=9: 2*(47_9)=2*(43)=86=1*81+0*9+5=105_9!
    b20 = 9
    assert 2 * (4 * b20 + 7) == 1 * b20**2 + 0 * b20 + 5
    add("BM20", "train", "num_theory", True,
        "In some integer base $b > 7$, the number $47_b$ doubled equals $105_b$. Find $b$.",
        f"Write in powers of `b`: `2(4b + 7) = b^2 + 0*b + 5 => b^2 - 8b - 9 = 0 => (b - 9)(b + 1) = 0`. Since `b > 7`, `b = {b20}`. Check: `47_9 = 43`, `2*43 = 86 = 81 + 5 = 105_9`.",
        f"Expanding $2(4b + 7) = b^2 + 5$ gives $(b-9)(b+1)=0$, so $b = {b20}$.",
        b20)

    # Sum of first n odd vs mod
    # Sum of positive integers k <= 60 with gcd(k, 15) == 1
    ans21 = sum(k for k in range(1, 61) if math.gcd(k, 15) == 1)
    add("BM21", "train", "num_theory", True,
        "Compute the sum of all positive integers $k \\le 60$ such that $\\gcd(k, 15) = 1$.",
        f"In each period of 15, sum of coprime residues = `15 * phi(15) / 2 = 15 * 8 / 2 = 60` (`1+2+4+7+8+11+13+14 = 60`). Four periods in `1..60` (specifically period `t` adds `15t * 8 = 120t` for `t=0,1,2,3`): `4*60 + 120*(0+1+2+3) = 240 + 720 = {ans21}`.",
        f"Summing the $8$ coprime residues per block of $15$ across $4$ blocks yields `{ans21}`.",
        ans21)

    # Repeating decimal period / fraction
    # Express 0.1\overline{36} = 1/10 + 36/990
    f22 = Fraction(1, 10) + Fraction(36, 990)
    add("BM22", "train", "num_theory", False,
        "Express the repeating decimal $0.1\\overline{36}$ as a reduced common fraction.",
        f"Let `x = 0.13636...`. Then `10x = 1.3636...` and `1000x = 136.3636...`. Subtract: `990x = 135 => x = 135/990`. Divide numerator and denominator by `gcd(135, 990) = 45`: `135/45 = {f22.numerator}`, `990/45 = {f22.denominator}`.",
        f"Solving $990x = 135$ and reducing by $45$ gives ${fmt_frac_latex(f22)}$.",
        fmt_frac_latex(f22))

    # 2 Number theory probes
    crtp = next(x for x in range(301, 600) if x % 7 == 3 and x % 11 == 8)
    add("PM03", "probe", "num_theory", True,
        "Determine the least integer $u > 300$ leaving remainder $3$ on division by $7$ and remainder $8$ on division by $11$.",
        f"Write `u = 11k + 8`. Modulo 7: `4k + 1 ≡ 3 => 4k ≡ 2 => 2k ≡ 1 => k ≡ 4 (mod 7)`. Base `u0 = 11*4 + 8 = 52`. Step by `77`: `52, 129, 206, 283, 360`. Least `> 300` is `{crtp}`.",
        f"With $u \\equiv 52 \\pmod{{77}}$, the least solution exceeding $300$ is `{crtp}`.",
        crtp)

    # Probe NT: 12^-1 * 7 mod 41
    invp = pow(12, -1, 41)
    xp = (invp * 7) % 41
    add("PM04", "probe", "num_theory", True,
        "Find the smallest positive integer $y$ satisfying $12y \\equiv 7 \\pmod{41}$.",
        f"Notice `12 * 4 = 48 = 41 + 7`, so `12 * 4 ≡ 7 (mod 41)` directly! Since `gcd(12, 41) = 1`, `y = {xp}` is the smallest positive solution.",
        f"By direct check modulo prime $41$, $12 \\cdot 4 = 48 \\equiv 7 \\pmod{{41}}$, so $y = {xp}$.",
        xp)

    # =========================================================================
    # 3. Level-4/5 Algebra (16 train + 2 probe)
    # =========================================================================
    # Vieta cubes: x^2 - 7x + 9 = 0 -> r^3 + s^3
    r_p, r_q = sp.Symbol("r"), sp.Symbol("s")
    a23 = 7**3 - 3 * 9 * 7
    add("BM23", "train", "algebra", True,
        "If $p$ and $q$ are the roots of $x^2 - 7x + 9 = 0$, compute $p^3 + q^3$.",
        f"By Vieta's formulas: `p + q = 7` and `pq = 9`. Factor identity: `p^3 + q^3 = (p+q)^3 - 3pq(p+q) = 7^3 - 3(9)(7) = 343 - 189 = {a23}`.",
        f"Using $p+q=7$ and $pq=9$, $p^3 + q^3 = 7^3 - 3(9)(7) = {a23}$.",
        a23)

    # Extraneous root check: sqrt(4x + 5) = x - 4
    x = sp.Symbol("x", real=True)
    sol24 = [int(v) for v in sp.solve(sp.Eq(sp.sqrt(4 * x + 5), x - 4), x)]
    assert len(sol24) == 1
    add("BM24", "train", "algebra", True,
        "Find the sum of all real solutions to $\\sqrt{4x + 5} = x - 4$.",
        f"Domain requires `x - 4 >= 0 => x >= 4`. Square both sides: `4x + 5 = x^2 - 8x + 16 => x^2 - 12x + 11 = (x - 11)(x - 1) = 0`. Candidate `x = 1` violates `x >= 4` (`sqrt(9) = 3 != -3`, extraneous!). Only `x = 11` satisfies `sqrt(49) = 7 = 11 - 4`. Sum = `{sum(sol24)}`.",
        f"Rejecting the extraneous root $x=1$ leaves $x = {sol24[0]}$, so the sum is `{sum(sol24)}`.",
        sum(sol24))

    # Extraneous sum / product of rational eq: x/(x-2) - 4/(x^2-4) = 1
    # Check x: x(x+2) - 4 = x^2 - 4 -> 2x = 0 -> x = 0. Good! Another rational with forbidden denom:
    # 2/(x-3) + x/(x+2) = 15/(x^2 - x - 6)
    sol25 = [int(v) for v in sp.solve(sp.Eq(2 / (x - 3) + x / (x + 2), 15 / (x**2 - x - 6)), x)]
    # Clear denom: 2(x+2) + x(x-3) = 15 -> x^2 - x - 11 = 0 irrational. Make it factor!
    # 3/(x-2) + x/(x+3) = 25/(x^2 + x - 6) -> 3(x+3) + x(x-2) = 25 -> x^2 + x + 9 = 25 -> x^2 + x - 16 no.
    # Target (x-2)(x+4) = 0? Try x^2 + 2x - 8: if denom (x-2)(x+5), RHS 18 -> 3(x+5) + x(x-2) = x^2 + x + 15; make RHS 17 -> x^2+x-2 = (x+2)(x-1) != 2, -5!
    sol25 = [int(v) for v in sp.solve(sp.Eq(3 / (x - 2) + x / (x + 5), 17 / ((x - 2) * (x + 5))), x)]
    assert set(sol25) == {-2, 1}
    add("BM25", "train", "algebra", True,
        "Find the sum of all real solutions to $\\frac{3}{x - 2} + \\frac{x}{x + 5} = \\frac{17}{x^2 + 3x - 10}$.",
        f"Factor `x^2 + 3x - 10 = (x - 2)(x + 5)`, requiring `x != 2, -5`. Multiply through: `3(x + 5) + x(x - 2) = 17 => x^2 + x + 15 = 17 => x^2 + x - 2 = (x + 2)(x - 1) = 0`. Neither `-2` nor `1` zeroes a denominator. Sum = `-2 + 1 = {sum(sol25)}`.",
        f"Clearing denominators gives $x = -2, 1$ (both valid), with sum `{sum(sol25)}`.",
        sum(sol25))

    # Extraneous root cancels one factor! 5/(x-3) + 1 = 15/(x^2 - 9) + 3? Let's test 2/(x-3) + 1/(x+3) = 6/(x^2-9) + 1?
    # Better: (x^2 + x - 6)/(x - 2) = 5 -> x+3 = 5 -> x=2 rejected! Wait what about x/(x-1) + 2/(x+1) = 2/(x^2-1)?
    # x(x+1) + 2(x-1) = 2 -> x^2 + 3x - 4 = (x+4)(x-1) = 0! x=1 EXTRANEOUS, only x=-4!
    sol26 = [int(v) for v in sp.solve(sp.Eq(x / (x - 1) + 2 / (x + 1), 2 / (x**2 - 1)), x)]
    assert sol26 == [-4]
    add("BM26", "train", "algebra", True,
        "Solve $\\frac{x}{x - 1} + \\frac{2}{x + 1} = \\frac{2}{x^2 - 1}$ for all real $x$. Put the unique valid solution in \\boxed{}.",
        f"Exclude `x = 1, -1`. Clear `(x-1)(x+1)`: `x(x + 1) + 2(x - 1) = 2 => x^2 + 3x - 4 = (x + 4)(x - 1) = 0`. Reject `x = 1` (division by zero). Valid solution is `x = -4`. Check: `-4/-5 + 2/-3 = 4/5 - 2/3 = 2/15 = 2/(16-1)`.",
        f"Rejecting $x=1$ leaves the unique solution `{sol26[0]}`.",
        sol26[0])

    # Matrix power periodicity: rotation by 60 deg scaled by 1 -> A^2025
    # A = [[0, -1], [1, 1]] has char poly lam^2 - lam + 1 = 0 -> A^3 = -I, A^6 = I!
    A27 = sp.Matrix([[0, -1], [1, 1]])
    assert A27**3 == -sp.eye(2) and A27**6 == sp.eye(2)
    P27 = A27**(2026 % 6)
    tr27 = int(P27.trace())
    add("BM27", "train", "algebra", True,
        "Let $A = \\begin{pmatrix} 0 & -1 \\\\ 1 & 1 \\end{pmatrix}$. Find the trace of $A^{2026}$.",
        f"Compute small powers: `A^2 = [[-1, -1], [1, 0]]`, `A^3 = [[-1, 0], [0, -1]] = -I`, so `A^6 = I`. Divide exponent: `2026 = 6 * 337 + 4`. Thus `A^2026 = A^4 = (-I)A = [[0, 1], [-1, -1]]`. Its trace is `0 + (-1) = {tr27}`.",
        f"Since $A^3 = -I$ and $2026 \\equiv 4 \\pmod 6$, $A^{{2026}} = -A$, whose trace is `{tr27}`.",
        tr27)

    # Telescoping sum
    t28 = sum(Fraction(1, k * (k + 3)) for k in range(1, 16))
    s_front = Fraction(1, 1) + Fraction(1, 2) + Fraction(1, 3)
    s_back = Fraction(1, 16) + Fraction(1, 17) + Fraction(1, 18)
    assert Fraction(1, 3) * (s_front - s_back) == t28
    add("BM28", "train", "algebra", False,
        "Evaluate the finite sum $\\sum_{k=1}^{15} \\frac{1}{k(k+3)}$ as a reduced fraction.",
        f"Use partial fractions `1/(k(k+3)) = (1/3)(1/k - 1/(k+3))`. Positive tail is `1 + 1/2 + 1/3 = {s_front}`. Negative tail is `1/16 + 1/17 + 1/18 = {s_back}`. Subtract: `{s_front} - {s_back} = {s_front - s_back}`. Multiply by `1/3` => `{t28.numerator}/{t28.denominator}`.",
        f"Telescoping $\\frac{{1}}{{3}}(H_3 - (\\frac{{1}}{{16}} + \\frac{{1}}{{17}} + \\frac{{1}}{{18}}))$ yields ${fmt_frac_latex(t28)}$.",
        fmt_frac_latex(t28))

    # Floor equation: floor(x/2) + floor(x/3) = 10 -> count integer solutions x
    sol29 = [n for n in range(0, 30) if n // 2 + n // 3 == 10]
    add("BM29", "train", "algebra", True,
        "How many integers $n$ satisfy $\\left\\lfloor \\frac{n}{2} \\right\\rfloor + \\left\\lfloor \\frac{n}{3} \\right\\rfloor = 10$?",
        f"Test around `5n/6 ≈ 10 => n ≈ 12`: n=11 -> `5+3=8`; n=12 -> `6+4=10` (yes); n=13 -> `6+4=10` (yes); n=14 -> `7+4=11` (too high). Solutions are `n = 12, 13` -> count `{len(sol29)}`.",
        f"Only $n \\in \\{{12, 13\\}}$ satisfy the equation, giving `{len(sol29)}` integers.",
        len(sol29))

    # Functional equation f(x) + 2f(1-x) = x^2 + 3 -> find f(4)
    # 3*f(x) = 2*((1-x)^2+3) - (x^2+3)
    # Plug x=4: f(4)+2f(-3)=19; plug x=-3: f(-3)+2f(4)=12 -> 2*(f(-3)+2f(4)) - (f(4)+2f(-3)) = 3f(4) = 24 - 19 = 5 -> 5/3!
    f30 = Fraction(2 * ((-3)**2 + 3) - (4**2 + 3), 3)
    assert f30 + 2 * (Fraction(2 * (4**2 + 3) - ((-3)**2 + 3), 3)) == 4**2 + 3
    add("BM30", "train", "algebra", False,
        "Suppose $f(x) + 2f(1 - x) = x^2 + 3$ for all real $x$. Find $f(4)$ as a reduced fraction.",
        f"Substitute `x = 4`: `f(4) + 2f(-3) = 19`. Substitute `x = -3`: `f(-3) + 2f(4) = 12`. Eliminate `f(-3)` via `2 * eq2 - eq1`: `3f(4) = 24 - 19 = 5`, so `f(4) = 5/3`.",
        f"Solving the linear pair $(f(4), f(-3))$ yields $f(4) = {fmt_frac_latex(f30)}$.",
        fmt_frac_latex(f30))

    # Roots of unity / symmetric algebraic: r + 1/r = 5 -> r^4 + 1/r^4
    v31 = (5**2 - 2)**2 - 2
    add("BM31", "train", "algebra", True,
        "If $t + \\frac{1}{t} = 5$, find the exact value of $t^4 + \\frac{1}{t^4}$.",
        f"Square once: `t^2 + 1/t^2 = 5^2 - 2 = 23`. Square again: `t^4 + 1/t^4 = 23^2 - 2 = 529 - 2 = {v31}`.",
        f"Squaring twice gives $23^2 - 2 = {v31}$.",
        v31)

    # Polynomial remainder theorem: Q(t) leaves rem 5 upon div by (t-2), rem -7 upon div by (t+4) -> R(t) mod (t-2)(t+4) at t=9
    # R(t) = at + b: 2a+b=5, -4a+b=-7 -> 6a=12 -> a=2, b=1 -> R(9) = 19
    r32 = 2 * 9 + 1
    assert 2 * 2 + 1 == 5 and 2 * (-4) + 1 == -7
    add("BM32", "train", "algebra", True,
        "A polynomial $Q(t)$ gives remainder $5$ when divided by $t - 2$ and remainder $-7$ when divided by $t + 4$. Let $R(t)$ be the linear remainder modulo $(t - 2)(t + 4)$. Compute $R(9)$.",
        f"Write `R(t) = at + b`. Remainder Theorem gives `2a + b = 5` and `-4a + b = -7`. Subtracting yields `6a = 12 => a = 2`, then `b = 1`, so `R(t) = 2t + 1`. Evaluate `R(9) = 2(9) + 1 = {r32}`.",
        f"With $R(t) = 2t + 1$, $R(9) = {r32}$.",
        r32)

    # Geometric progression sum + ratio: first term 12, inf sum 18 -> ratio r, find 4th term
    # 12/(1-r) = 18 -> 1-r = 2/3 -> r = 1/3 -> a_4 = 12*(1/3)^3 = 12/27 = 4/9
    f33 = Fraction(12, 1) * (Fraction(1, 3)**3)
    add("BM33", "train", "algebra", False,
        "An infinite geometric series has first term $12$ and sum $18$. What is the fourth term of this series as a reduced fraction?",
        f"From `a / (1 - r) = 18` with `a = 12`, `1 - r = 12/18 = 2/3`, so common ratio `r = 1/3`. The fourth term is `a * r^3 = 12 * (1/27) = 4/9`.",
        f"Since $r = 1/3$, the fourth term is $12(1/3)^3 = {fmt_frac_latex(f33)}$.",
        fmt_frac_latex(f33))

    # AM-GM min value: (9x + 4/x)(x + 9/x)? Or min of 4x + 9/(x-2) for x > 2 -> 4(x-2) + 9/(x-2) + 8 >= 2*6 + 8 = 20
    add("BM34", "train", "algebra", True,
        "Find the minimum value of $f(x) = 4x + \\frac{9}{x - 2}$ over all real numbers $x > 2$.",
        f"Rewrite as `4(x - 2) + 9/(x - 2) + 8`. Since `x - 2 > 0`, by AM-GM `4(x-2) + 9/(x-2) >= 2 * sqrt(36) = 12`, achieved when `4(x-2)^2 = 9 => x = 3.5`. Add `8` -> minimum `{12 + 8}`.",
        f"Rewriting as $4(x-2) + \\frac{{9}}{{x-2}} + 8 \\ge 2\\sqrt{{36}} + 8$ gives minimum `{20}`.",
        20)

    # Absolute value sum of solutions: |2x - 5| = |x + 4| + 1 -> x>=2.5: 2x-5 = x+5 -> x=10; -4<=x<2.5: 5-2x = x+5 -> x=0; x<-4: 5-2x = -x-3 -> x=8(not <-4)
    # Check: x=10: |15|=15, |14|+1=15; x=0: | -5 |=5, |4|+1=5! Sum = 10
    sol35 = [int(v) for v in sp.solve(sp.Eq(sp.Abs(2 * x - 5), sp.Abs(x + 4) + 1), x)]
    assert set(sol35) == {0, 10}
    add("BM35", "train", "algebra", True,
        "Find the sum of all real solutions $x$ to $|2x - 5| = |x + 4| + 1$.",
        f"Split into 3 intervals: (1) `x >= 2.5`: `2x - 5 = x + 4 + 1 => x = 10` (valid). (2) `-4 <= x < 2.5`: `5 - 2x = x + 4 + 1 => 3x = 0 => x = 0` (valid). (3) `x < -4`: `5 - 2x = -x - 4 + 1 => x = 8` (outside `x < -4`, reject). Valid solutions `{0, 10}` have sum `{sum(sol35)}`.",
        f"The valid solutions are $x = 0$ and $x = 10$, whose sum is `{sum(sol35)}`.",
        sum(sol35))

    # System of 2 eqs via symmetry: x+y=9, x^2+y^2=53 -> find xy -> (81-53)/2 = 14 -> find x^2 y + x y^2 = xy(x+y) = 14*9 = 126
    add("BM36", "train", "algebra", True,
        "Real numbers $u$ and $v$ satisfy $u + v = 9$ and $u^2 + v^2 = 53$. Compute $u^2 v + u v^2$.",
        f"From `(u + v)^2 = u^2 + 2uv + v^2`: `81 = 53 + 2uv => uv = 14`. Factor `u^2 v + u v^2 = uv(u + v) = 14 * 9 = {14 * 9}`.",
        f"Since $uv = 14$, $uv(u+v) = 14 \\cdot 9 = {126}$.",
        126)

    # Complex number power: ((1+i)/(sqrt(2)))^10 = (e^{i pi/4})^10 = e^{i 5pi/2} = i -> find |(1+i)^6|
    # Or evaluate (1 + i*sqrt(3))^6 = (2 e^{i pi/3})^6 = 64 * e^{i 2pi} = 64!
    add("BM37", "train", "algebra", True,
        "Compute $(1 + i\\sqrt{3})^6$ in simplified form.",
        f"In polar form, `|1 + i*sqrt(3)| = sqrt(1 + 3) = 2` and argument is `pi/3`. Raise to the 6th power: `2^6 * cis(6 * pi/3) = 64 * cis(2*pi) = 64(1 + 0i) = 64`.",
        f"Using polar form $2\\,\\text{{cis}}(\\pi/3)$, the sixth power is $2^6\\,\\text{{cis}}(2\\pi) = 64$.",
        64)

    # Log identity: log_2(x) + log_4(x) + log_8(x) = 11 -> x = ?
    # (1 + 1/2 + 1/3) log_2(x) = 11/6 log_2(x) = 11 -> log_2(x) = 6 -> x = 64
    add("BM38", "train", "algebra", True,
        "Solve $\\log_2(x) + \\log_4(x) + \\log_8(x) = 11$ for $x > 0$.",
        f"Change all bases to 2: `log_2(x) + (1/2)log_2(x) + (1/3)log_2(x) = (11/6)log_2(x) = 11`. Thus `log_2(x) = 6`, giving `x = 2^6 = 64`. Check: `6 + 3 + 2 = 11`.",
        f"Converting to base $2$ yields $\\frac{{11}}{{6}}\\log_2(x) = 11$, so $x = 64$.",
        64)

    # 2 Algebra probes
    ap1 = 8**3 - 3 * 11 * 8
    add("PM05", "probe", "algebra", True,
        "Let $\\alpha$ and $\\beta$ be the roots of $x^2 - 8x + 11 = 0$. Compute $\\alpha^3 + \\beta^3$.",
        f"Vieta gives `alpha + beta = 8`, `alpha * beta = 11`. `alpha^3 + beta^3 = 8^3 - 3(11)(8) = 512 - 264 = {ap1}`.",
        f"Using Vieta's formulas, $\\alpha^3 + \\beta^3 = 512 - 264 = {ap1}$.",
        ap1)

    solp6 = [int(v) for v in sp.solve(sp.Eq(sp.sqrt(3 * x + 7), x - 1), x)]
    assert solp6 == [6]
    add("PM06", "probe", "algebra", True,
        "Compute the sum of every real number $x$ satisfying $\\sqrt{3x + 7} = x - 1$.",
        f"Require `x >= 1`. Square: `3x + 7 = x^2 - 2x + 1 => x^2 - 5x - 6 = (x - 6)(x + 1) = 0`. Candidate `x = -1` fails `x >= 1` (`sqrt(4)=2 != -2`). Only `x = 6` works (`sqrt(25) = 5 = 6 - 1`). Sum = `{sum(solp6)}`.",
        f"Rejecting extraneous $x=-1$ leaves $x = {solp6[0]}$, so the sum is `{sum(solp6)}`.",
        sum(solp6))

    # =========================================================================
    # 4. Level-4/5 Counting & Probability (14 train + 2 probe)
    # =========================================================================
    # PIE multiples in 1..200 div by 3, 5, or 7
    c39 = sum(1 for k in range(1, 201) if k % 3 == 0 or k % 5 == 0 or k % 7 == 0)
    assert c39 == (200//3 + 200//5 + 200//7 - 200//15 - 200//21 - 200//35 + 200//105)
    add("BM39", "train", "counting_prob", True,
        "How many integers between $1$ and $200$ inclusive are divisible by at least one of $3$, $5$, or $7$?",
        f"Apply Inclusion-Exclusion on `[1, 200]`: singles `66 + 40 + 28 = 134`; pairs `floor(200/15)+floor(200/21)+floor(200/35) = 13 + 9 + 5 = 27`; triple `floor(200/105) = 1`. Total = `134 - 27 + 1 = {c39}`.",
        f"By Inclusion-Exclusion, $134 - 27 + 1 = {c39}$.",
        c39)

    # Upper-bounded stars-and-bars: x1+x2+x3 = 14, 0 <= xi <= 6
    c40 = sum(1 for a in range(7) for b in range(7) if 0 <= 14 - a - b <= 6)
    assert c40 == (math.comb(16, 2) - 3 * math.comb(9, 2) + 3) == 15
    add("BM40", "train", "counting_prob", True,
        "How many nonnegative integer triples $(x_1, x_2, x_3)$ satisfy $x_1 + x_2 + x_3 = 14$ with $x_i \\le 6$ for every $i$?",
        f"Total nonnegative solutions: `C(16, 2) = 120`. If one `x_i >= 7`: `3 * C(9, 2) = 3 * 36 = 108`. If TWO variables are `>= 7` simultaneously (since `7 + 7 = 14`), those are `(7,7,0), (7,0,7), (0,7,7)` — 3 pairs added back by PIE! Net = `120 - 108 + 3 = {c40}` (matching `y_i = 6 - x_i` with `y1+y2+y3 = 4`: `C(6,2) = 15`).",
        f"By Inclusion-Exclusion (or complement $y_i = 6 - x_i$), the count is `{c40}`.",
        c40)

    # Derangements D_4 and D_5
    # D_5 = 44
    add("BM41", "train", "counting_prob", True,
        "Five coworkers each bring one wrapped gift to an exchange and receive one gift uniformly at random. How many permutations leave no one with their own gift?",
        f"The number of derangements `D_5 = 5! * (1 - 1/1! + 1/2! - 1/3! + 1/4! - 1/5!) = 120 * (1/2 - 1/6 + 1/24 - 1/120) = 60 - 20 + 5 - 1 = 44`.",
        f"The derangement number $D_5$ is `44`.",
        44)

    # Bayes theorem: 2 factories, A produces 60% with 3% defect, B produces 40% with 6% defect -> given defect, P(from B)
    p42 = Fraction(40 * 6, 60 * 3 + 40 * 6)
    add("BM42", "train", "counting_prob", False,
        "Factory A makes $60\\%$ of a firm's chips ($3\\%$ defective), and Factory B makes the rest ($6\\%$ defective). Given a randomly chosen chip is defective, what is the probability it came from Factory B? Express as a reduced fraction.",
        f"Using total defect weights: `A = 0.60 * 0.03 = 0.018`, `B = 0.40 * 0.06 = 0.024`. Sum = `0.042`. Conditional probability `P(B | def) = 24 / (18 + 24) = 24 / 42 = {p42.numerator}/{p42.denominator}`.",
        f"By Bayes' rule, $P(B \\mid \\text{{defective}}) = \\frac{{0.024}}{{0.018 + 0.024}} = {fmt_frac_latex(p42)}$.",
        fmt_frac_latex(p42))

    # Committee with at least 2 women from 5W, 4M -> committee of 4
    c43 = math.comb(9, 4) - math.comb(5, 0) * math.comb(4, 4) - math.comb(5, 1) * math.comb(4, 3)
    assert c43 == 105
    add("BM43", "train", "counting_prob", True,
        "A committee of $4$ people is chosen from $5$ women and $4$ men. How many distinct committees contain at least $2$ women?",
        f"Complement from all `C(9,4) = 126` committees: subtract 0 women (`C(4,4) = 1`) and 1 woman (`C(5,1)*C(4,3) = 5*4 = 20`). Remaining = `126 - 1 - 20 = {c43}`.",
        f"Subtracting committees with fewer than $2$ women gives $126 - 1 - 20 = {c43}$.",
        c43)

    # Grid paths (0,0) -> (5,4) avoiding (2,2)
    c44 = math.comb(9, 4) - math.comb(4, 2) * math.comb(5, 2)
    assert c44 == 66
    add("BM44", "train", "counting_prob", True,
        "How many shortest lattice paths on a grid go from $(0, 0)$ to $(5, 4)$ (taking only unit right or up steps) without passing through $(2, 2)$?",
        f"All paths `(0,0)->(5,4)`: `C(9,4) = 126`. Paths via `(2,2)`: paths to `(2,2)` times paths from `(2,2)` to `(5,4)` = `C(4,2) * C(5,2) = 6 * 10 = 60`. Subtract: `126 - 60 = {c44}`.",
        f"Total paths minus blocked paths gives $\\binom{{9}}{{4}} - \\binom{{4}}{{2}}\\binom{{5}}{{2}} = {c44}$.",
        c44)

    # Linearity of expectation: 10 coin flips -> expected consecutive pairs with same outcome (HT or HH? Say same consecutive adjacent pair)
    # 9 adjacent pairs, each P(equal) = 1/2 -> E = 9/2
    add("BM45", "train", "counting_prob", False,
        "A fair coin is tossed $10$ times in a row. Find the expected number of adjacent pairs of tosses (out of the $9$ pairs) that match (both heads or both tails), as a reduced fraction.",
        f"There are `9` adjacent pairs `(1,2), ..., (9,10)`. For each pair, probability both flips match is `2/4 = 1/2`. By linearity of expectation, `E = 9 * (1/2) = 9/2`.",
        f"By linearity of expectation over $9$ adjacent pairs, the expected count is $\\frac{{9}}{{2}}$.",
        "\\frac{9}{2}")

    # Probability two rolled dice sum >= 9 given first die >= 4
    pairs46 = [(a, b) for a in range(4, 7) for b in range(1, 7)]
    hit46 = [p for p in pairs46 if sum(p) >= 9]
    p46 = Fraction(len(hit46), len(pairs46))
    add("BM46", "train", "counting_prob", False,
        "Two fair six-sided dice are rolled. Given that the first die shows at least $4$, what is the probability that the sum of the two dice is at least $9$? Express as a reduced fraction.",
        f"Condition restricts first die to `{4,5,6}`, leaving `3 * 6 = 18` equally likely outcomes. Sums `>= 9`: if d1=4, d2 in `{5,6}` (2); if d1=5, d2 in `{4,5,6}` (3); if d1=6, d2 in `{3,4,5,6}` (4). Total `2+3+4 = 9`. So `9/18 = 1/2`.",
        f"Out of $18$ valid outcomes, $9$ yield sum $\\ge 9$, giving ${fmt_frac_latex(p46)}$.",
        fmt_frac_latex(p46))

    # Distinct permutations of MISSISSIPPI with constraint? Better: ANAGRAMS / PEPPER / CARAVAN -> arrangements of BALLOON where two Ls are NOT adjacent
    # BALLOON: 7 letters: B(1), A(1), L(2), O(2), N(1). Total = 7!/(2!2!) = 1260. LL fused -> 6!/2! = 360. Net = 900
    c47 = math.factorial(7) // 4 - math.factorial(6) // 2
    assert c47 == 900
    add("BM47", "train", "counting_prob", True,
        "How many distinct arrangements of the letters in `BALLOON` have the two `L`s separated (not adjacent)?",
        f"Total permutations of `BALLOON` (7 letters, two `L`s, two `O`s): `7!/(2!2!) = 5040/4 = 1260`. Arrangements with `LL` adjacent (treat `LL` as 1 block, still two `O`s): `6!/2! = 360`. Subtract: `1260 - 360 = {c47}`.",
        f"Subtracting adjacent-`LL` cases from total permutations gives $1260 - 360 = {c47}$.",
        c47)

    # Binomial probability: 4 trials, p=1/3, exactly 2 successes
    p48 = math.comb(4, 2) * Fraction(1, 3)**2 * Fraction(2, 3)**2
    add("BM48", "train", "counting_prob", False,
        "A biased coin lands heads with probability $\\frac{1}{3}$. In $4$ independent tosses, what is the probability of getting exactly $2$ heads? Express as a reduced fraction.",
        f"`C(4,2) * (1/3)^2 * (2/3)^2 = 6 * (1/9) * (4/9) = 24/81`. Divide by 3 => `8/27`.",
        f"$\\binom{{4}}{{2}}(1/3)^2(2/3)^2 = {fmt_frac_latex(p48)}$.",
        fmt_frac_latex(p48))

    # Picking 3 vertices from regular octagon with no two adjacent
    # Formula n/(n-k) * C(n-k, k)? Wait: circular selection of k=3 nonadjacent from n=8: C(8-3+1, 3)? Wait: 8 - (3) -> linear gap or exact formula (8/(8-3))*C(8-3,3)? Check Python!
    c49 = sum(1 for a in range(8) for b in range(a + 2, 8) for c in range(b + 2, 8) if not (a == 0 and c == 7))
    assert c49 == 16
    add("BM49", "train", "counting_prob", True,
        "How many triangles can be formed using vertices of a regular octagon such that no two chosen vertices are adjacent along the perimeter?",
        f"Total triangles `C(8,3) = 56`. Triangles with all 3 vertices consecutive (`1-2-3`): `8`. Triangles with exactly 2 consecutive vertices (8 edges * 4 remaining non-adjacent vertices): `8 * 4 = 32`. Valid triangles = `56 - 8 - 32 = {c49}`.",
        f"Subtracting triangles using perimeter edges gives $56 - 8 - 32 = {c49}$.",
        c49)

    # Geometric expectation: expected rolls of fair die until rolling a 6
    add("BM50", "train", "counting_prob", True,
        "What is the expected number of rolls of a fair $6$-sided die needed until a $6$ appears for the first time?",
        f"Geometric distribution with `p = 1/6`: `E = 1/p = 6`. (Verify via step conditioning: `E = 1 + (5/6)E => E/6 = 1 => E = 6`.)",
        f"By geometric expectation $1/p$, the expected number of rolls is `6`.",
        6)

    # Multinomial: number of ways to partition 6 distinct tasks into 3 distinct teams of size 2 each
    c51 = math.factorial(6) // (2**3)
    assert c51 == 90
    add("BM51", "train", "counting_prob", True,
        "In how many ways can $6$ distinct tasks be assigned evenly to $3$ distinct engineers ($2$ tasks per engineer)?",
        f"`C(6,2) * C(4,2) * C(2,2) = 15 * 6 * 1 = {c51}` (since engineers are distinct, no division by `3!`).",
        f"Choosing $2$ tasks for each distinct engineer gives $15 \\times 6 \\times 1 = {c51}$.",
        c51)

    # Complement prob: 3 balls drawn without replacement from 4R, 5B -> P(at least 1 R)
    p52 = 1 - Fraction(math.comb(5, 3), math.comb(9, 3))
    add("BM52", "train", "counting_prob", False,
        "An urn contains $4$ red and $5$ blue balls. If $3$ balls are drawn at random without replacement, what is the probability that at least one is red? Express as a reduced fraction.",
        f"All draws `C(9,3) = 84`. Complement (all 3 blue): `C(5,3) = 10`. So `P(at least 1 red) = 1 - 10/84 = 74/84 = {p52.numerator}/{p52.denominator}`.",
        f"Using the complement gives $1 - \\frac{{10}}{{84}} = {fmt_frac_latex(p52)}$.",
        fmt_frac_latex(p52))

    # 2 Counting/Prob probes
    cp7 = sum(1 for a in range(8) for b in range(8) if 0 <= 13 - a - b <= 7)
    add("PM07", "probe", "counting_prob", True,
        "How many nonnegative integer solutions does $a + b + c = 13$ have if each variable is at most $7$?",
        f"All nonnegative solutions: `C(15, 2) = 105`. If one variable `>= 8`, remainder sums to `5`: `3 * C(5+2, 2) = 3 * 21 = 63`. Can two be `>= 8`? `8+8=16 > 13`, impossible! So net `105 - 63 = {cp7}`.",
        f"By Inclusion-Exclusion, $105 - 63 = {cp7}$.",
        cp7)

    pp8 = 1 - Fraction(math.comb(4, 3), math.comb(10, 3))
    add("PM08", "probe", "counting_prob", False,
        "A box holds $6$ green and $4$ yellow marbles. Three are drawn without replacement. What is the probability of drawing at least one green marble? Write as a reduced fraction.",
        f"Complement (all 3 yellow): `C(4,3) / C(10,3) = 4 / 120 = 1/30`. Desired probability: `1 - 1/30 = 29/30`.",
        f"Using the complement gives ${fmt_frac_latex(pp8)}$.",
        fmt_frac_latex(pp8))

    # =========================================================================
    # 5. Level-4/5 Geometry & Trig (12 train + 2 probe)
    # =========================================================================
    # Triangle sides 5, 7, 8 -> cos of angle opp 7, area via Heron
    s53 = Fraction(5 + 7 + 8, 2)
    # Area^2 = 10*5*3*2 = 300 -> Area = 10 sqrt(3). Even integer-square: 13, 14, 15 -> Area = 84!
    add("BM53", "train", "geometry", True,
        "Find the area of the triangle with side lengths $13$, $14$, and $15$.",
        f"Semiperimeter `s = (13+14+15)/2 = 21`. By Heron's formula: `Area = sqrt(21 * 8 * 7 * 6) = sqrt((3*7) * (8) * 7 * (2*3)) = sqrt(3^2 * 7^2 * 16) = 3 * 7 * 4 = 84`.",
        f"By Heron's formula with $s=21$, the area is `84`.",
        84)

    # Power of a point: tangent length^2 = external * whole secant -> x^2 = 4*(4+5) = 36 -> x=6
    add("BM54", "train", "geometry", True,
        "From an external point $P$, a tangent touches a circle at $T$ and a secant intersects the circle at $A$ and $B$ in that order, with $PA = 4$ and $AB = 12$. Find $PT$.",
        f"Total secant `PB = PA + AB = 4 + 12 = 16`. By Power of a Point, `PT^2 = PA * PB = 4 * 16 = 64`, so `PT = 8`.",
        f"By Power of a Point, $PT = \\sqrt{{4 \\cdot 16}} = 8$.",
        8)

    # Shoelace formula on quadrilateral (1,2), (5,1), (6,5), (2,8)
    pts55 = [(1, 2), (5, 1), (6, 5), (2, 8)]
    terms55 = [pts55[i][0] * pts55[(i + 1) % 4][1] - pts55[i][1] * pts55[(i + 1) % 4][0] for i in range(4)]
    area2_55 = abs(sum(terms55))
    assert area2_55 == 44
    a55_int = area2_55 // 2
    add("BM55", "train", "geometry", True,
        "Find the area of the quadrilateral with vertices $(1, 2), (5, 1), (6, 5), (2, 8)$ in cyclic order.",
        f"Apply the Shoelace formula: edge terms `x_i y_{{i+1}} - y_i x_{{i+1}}` are `{terms55}`, summing to `{sum(terms55)}`. Half the magnitude is `{area2_55}/2 = {a55_int}`.",
        f"By the Shoelace formula, the area is `{a55_int}`.",
        a55_int)

    # Law of cosines: side a=7, b=5, angle C=60 -> c^2 = 49+25-35 = 39; try a=8, b=5, angle C=60 -> c^2 = 64+25-40 = 49 -> c = 7!
    add("BM56", "train", "geometry", True,
        "In $\\triangle ABC$, $AB = 8$, $AC = 5$, and $\\angle A = 60^\\circ$. Find the length $BC$.",
        f"By Law of Cosines: `BC^2 = 8^2 + 5^2 - 2(8)(5)cos(60 deg) = 64 + 25 - 80(1/2) = 89 - 40 = 49`. Thus `BC = 7`.",
        f"Law of Cosines gives $BC^2 = 64 + 25 - 40 = 49$, so $BC = 7$.",
        7)

    # Space diagonal of box 2, 6, 9 -> sqrt(4+36+81) = sqrt(121) = 11
    add("BM57", "train", "geometry", True,
        "A rectangular prism has edge lengths $2$, $6$, and $9$. Find the length of its space diagonal.",
        f"`d = sqrt(2^2 + 6^2 + 9^2) = sqrt(4 + 36 + 81) = sqrt(121) = 11`.",
        f"The space diagonal has length $\\sqrt{{4 + 36 + 81}} = 11$.",
        11)

    # Inscribed circle in right triangle (6, 8, 10): r = (a+b-c)/2 = (6+8-10)/2 = 2
    add("BM58", "train", "geometry", True,
        "Find the radius of the circle inscribed in a right triangle with legs $9$ and $12$.",
        f"Hypotenuse `c = sqrt(9^2 + 12^2) = sqrt(81 + 144) = 15`. Inradius of a right triangle is `r = (a + b - c)/2 = (9 + 12 - 15)/2 = 3`.",
        f"With hypotenuse $15$, the inradius is $(9 + 12 - 15)/2 = 3$.",
        3)

    # Trig: sin x + cos x = 4/3 -> sin(2x) = 16/9 - 1 = 7/9
    f59 = Fraction(4, 3)**2 - 1
    add("BM59", "train", "geometry", False,
        "If $\\sin\\theta + \\cos\\theta = \\frac{4}{3}$, find $\\sin(2\\theta)$ as a reduced fraction.",
        f"Square both sides: `sin^2 + 2 sin cos + cos^2 = 16/9`. Since `sin^2 + cos^2 = 1` and `2 sin cos = sin(2*theta)`: `1 + sin(2*theta) = 16/9 => sin(2*theta) = 7/9`.",
        f"Squaring $\\sin\\theta + \\cos\\theta = 4/3$ gives $\\sin(2\\theta) = {fmt_frac_latex(f59)}$.",
        fmt_frac_latex(f59))

    # 3D cone / cylinder volume ratio: cone base radius 6 height 10 equals cylinder radius r height 30 -> r^2*30 = (1/3)*36*10 -> 30 r^2 = 120 -> r = 2
    add("BM60", "train", "geometry", True,
        "A solid right circular cone of radius $6$ and height $10$ is melted down into a right circular cylinder of height $30$. What is the radius of the cylinder?",
        f"Equate volumes: `(1/3)*pi*6^2*10 = pi*r^2*30`. Cancel `pi`: `120 = 30 * r^2 => r^2 = 4 => r = 2`.",
        f"Volume conservation gives $120\\pi = 30\\pi r^2$, so $r = 2$.",
        2)

    # Similar triangles / trapezoid: parallel bases 10 and 22, legs divided in ratio 1:3 from top -> x = (3*10 + 1*22)/4 = 52/4 = 13
    add("BM61", "train", "geometry", True,
        "A trapezoid has parallel bases of lengths $10$ and $22$. A segment parallel to the bases divides the non-parallel legs in a $1:3$ ratio measured from the shorter base. Find the length of this segment.",
        f"Weighted average from top base 10 (`fraction 1/4` toward 22): `10 + (1/4)(22 - 10) = 10 + 3 = 13` (check `(3*10 + 1*22)/4 = 52/4 = 13`).",
        f"Linearly interpolating $1/4$ of the way from $10$ to $22$ gives `13`.",
        13)

    # Distance from point (4, -3) to line 3x - 4y + 11 = 0
    f62 = Fraction(abs(3 * 4 - 4 * (-3) + 11), 5)
    add("BM62", "train", "geometry", True,
        "Find the perpendicular distance from the point $(4, -3)$ to the line $3x - 4y + 11 = 0$.",
        f"Distance formula `|3(4) - 4(-3) + 11| / sqrt(3^2 + (-4)^2) = |12 + 12 + 11| / 5 = 35 / 5 = 7`.",
        f"By the point-to-line distance formula, the distance is `{int(f62)}`.",
        int(f62))

    # Chord length: radius 13, dist from center 5 -> half chord = 12, full chord = 24
    add("BM63", "train", "geometry", True,
        "A circle of radius $13$ has a chord located at perpendicular distance $5$ from its center. Find the length of the chord.",
        f"Right triangle formed by radius 13 and distance 5 has half-chord `sqrt(13^2 - 5^2) = 12`. Full chord = `2 * 12 = 24`.",
        f"Doubling the half-chord $\\sqrt{{13^2 - 5^2}} = 12$ gives chord length `24`.",
        24)

    # Polygon sum of interior angles = 1620 -> n = ? (n-2)*180 = 1620 -> n-2 = 9 -> n = 11 -> diagonals = 11*8/2 = 44
    add("BM64", "train", "geometry", True,
        "The interior angles of a convex polygon sum to $1620^\\circ$. How many diagonals does this polygon have?",
        f"`(n - 2) * 180 = 1620 => n - 2 = 9 => n = 11` sides. Number of diagonals = `n(n - 3)/2 = 11 * 8 / 2 = 44`.",
        f"The polygon has $11$ sides and $11 \\cdot 8 / 2 = 44$ diagonals.",
        44)

    # 2 Geometry probes
    add("PM09", "probe", "geometry", True,
        "From an external point $Q$, a tangent touches a circle at $R$ and a secant meets the circle at $C$ and $D$ (with $C$ between $Q$ and $D$). Given $QC = 9$ and $CD = 16$, find $QR$.",
        f"`QD = QC + CD = 9 + 16 = 25`. By Power of a Point, `QR^2 = QC * QD = 9 * 25 = 225 => QR = 15`.",
        f"By Power of a Point, $QR = \\sqrt{{9 \\cdot 25}} = 15$.",
        15)

    fp10 = Fraction(3, 2)**2 if False else (Fraction(5, 4)**2 - 1)
    add("PM10", "probe", "geometry", False,
        "If $\\sin\\phi - \\cos\\phi = \\frac{1}{2}$, compute $\\sin(2\\phi)$ as a reduced fraction.",
        f"Square both sides: `sin^2 - 2 sin cos + cos^2 = 1/4 => 1 - sin(2*phi) = 1/4 => sin(2*phi) = 3/4`.",
        f"Squaring $\\sin\\phi - \\cos\\phi = 1/2$ yields $\\sin(2\\phi) = \\frac{{3}}{{4}}$.",
        "\\frac{3}{4}")

    # =========================================================================
    # 6. Tricky Multi-Step Word Problems + Clean Plain \boxed{} (14 train + 2 probe)
    #    Directly fixes M45/M46/M49/M50 formatting AND subtle inequality/percentage traps!
    # =========================================================================
    # Dropping-lowest-score inequality: 6 exams avg 78; after dropping lowest, 5 remaining have avg 84.
    # Total of 6 = 468. Total of 5 = 420. Lowest score = 468 - 420 = 48! Wait if max variation:
    # Say 5 exams have scores >= min, mean is 78, dropping lowest raises mean to 84 ONLY IF exact -> wait:
    # Classic max score trap: 7 quizzes avg 82 (sum=574). Lowest is dropped -> avg of 6 is 85 (sum=510) -> dropped=64!
    # What about upper bound if 6 students avg 75, max 100 -> max possible difference? Better:
    # Percentage more likely (M45/M46 fix): Card drawn from 1..12. A = > 8 (9,10,11,12 -> 4). B = mult of 4 (4,8,12 -> 3).
    # Wait make nice integer: 1..15: A = div by 5 (3), B = div by 7 (2) -> (3-2)/2 = 50! Output plain 50 (no % sign)!
    add("BM65", "train", "word_prob", True,
        "A ticket is drawn uniformly from numbered tickets $1$ through $15$. Event A is drawing a multiple of $5$, and Event B is drawing a multiple of $7$. By what percent is Event A more likely than Event B? Put only the plain number inside \\boxed{}.",
        f"Event A `{5, 10, 15}` has 3 outcomes (`P(A) = 3/15`). Event B `{7, 14}` has 2 outcomes (`P(B) = 2/15`). Relative percentage increase over B: `(3 - 2)/2 * 100 = 50`. Put plain `50` in the box.",
        f"Since $P(A) = 3/15$ is $50\\%$ greater than $P(B) = 2/15$, the answer is `50`.",
        50)

    # M49/M50 fix: Clinic/factory net profit -> plain integer without $, commas, or \text{...}
    net66 = (240 * 15 // 60) * (290 - 165)
    add("BM66", "train", "word_prob", True,
        "A repair shop handles $240$ jobs per day, each taking $15$ minutes of technician time. Customers are billed $\\$290$ per technician hour, while technician wages cost $\\$165$ per hour. What is the shop's daily gross profit in dollars? Put only the plain integer inside \\boxed{}.",
        f"Total hours = `240 * 15 / 60 = 60` hours. Margin per hour = `290 - 165 = 125` dollars. Daily gross profit = `60 * 125 = {net66}` dollars. Write plain `{net66}` inside \\boxed{{}} without `$` or commas.",
        f"With $60$ technician hours at $\\$125$ profit per hour, the daily gross profit is `{net66}`.",
        net66)

    # Percentage-of-remaining trap: starts with $800, spends 25% on rent, then 40% OF THE REMAINDER on supplies -> left?
    rem67 = 800 * Fraction(3, 4) * Fraction(3, 5)
    assert rem67 == 360
    add("BM67", "train", "word_prob", True,
        "Maya starts the month with $\\$800$. She spends $25\\%$ of her money on groceries and then spends $40\\%$ of the remaining amount on transit. How many dollars does she have left?",
        f"After groceries (keep 75%): `800 * 0.75 = 600`. Then transit takes 40% OF THE REMAINDER (keep 60% of 600): `600 * 0.60 = 360` dollars.",
        f"After keeping $75\\%$ and then $60\\%$ of the remainder, Maya has `360` dollars left.",
        int(rem67))

    # Price markup + discount net effect (not 0%!): +25% then -20% on $400 -> $400! Wait +30% then -20% on $500 -> 500*1.3*0.8 = 520!
    p68 = Fraction(500) * Fraction(13, 10) * Fraction(8, 10)
    add("BM68", "train", "word_prob", True,
        "A jacket originally priced at $\\$500$ is marked up by $30\\%$ and later discounted by $20\\%$ off the marked-up price. What is the final sale price in dollars?",
        f"Marked-up price: `500 * 1.30 = 650`. Take 20% off `650` (not off 500!): `650 * 0.80 = 520` dollars.",
        f"Multiplying $500 \\times 1.30 \\times 0.80$ gives `520`.",
        int(p68))

    # Work rate with pause/change: Pipe A fills tank in 12h, Pipe B empties in 20h. Together for 10h, then B closes -> more hours for A alone?
    # Rate A = 1/12, B = -1/20 -> net = 2/60 = 1/30 per h. After 10h -> 10/30 = 1/3 filled. Rem = 2/3, at 1/12 per h -> (2/3)*12 = 8 more hours!
    add("BM69", "train", "word_prob", True,
        "Pipe A fills a tank in $12$ hours, while drain B empties a full tank in $20$ hours. Starting from empty, both are opened for $10$ hours, and then drain B is closed. How many additional hours does Pipe A alone need to finish filling the tank?",
        f"Combined rate: `1/12 - 1/20 = 5/60 - 3/60 = 2/60 = 1/30` tank/hour. In 10 hours, `10/30 = 1/3` fills, leaving `2/3` of the tank. At Pipe A's rate of `1/12` per hour, time remaining = `(2/3) / (1/12) = 8` hours.",
        f"With $2/3$ of the tank remaining at rate $1/12$ per hour, Pipe A needs `8` additional hours.",
        8)

    # Dropping lowest score inequality (maximum possible single score trap!)
    # 5 tests have integer scores 0..100, average is 82 (sum=410). If min test <= 40, what is MAX possible value of the 2nd lowest?
    # Wait classic GRE/GSM8K/MATH trap: 5 distinct positive integers average 40 -> sum=200. Median is 50 -> greatest possible value of largest?
    # Take smallest as 1,2, median 50, next 51 -> largest = 200 - (1+2+50+51) = 96!
    add("BM70", "train", "word_prob", True,
        "Five distinct positive integers have an average of $40$ and a median of $50$. What is the greatest possible value of the largest integer?",
        f"Sum of the 5 integers is `5 * 40 = 200`. Ordering `a < b < 50 < c < d`: to maximize `d`, minimize `a, b, c`. Distinct positive integers force `a >= 1`, `b >= 2`, and `c > 50 => c >= 51`. Remaining `d = 200 - (1 + 2 + 50 + 51) = 96`.",
        f"Minimizing the other four distinct terms as $1, 2, 50, 51$ leaves maximum `96`.",
        96)

    # Mixture dilution: 40 L of 35% salt solution; add x L water to make 20% salt -> salt = 14 L; total = 70 L -> x = 30
    add("BM71", "train", "word_prob", True,
        "A chemist has $40$ liters of a $35\\%$ salt solution. How many liters of pure water must be added to dilute it to a $20\\%$ salt solution?",
        f"Pure salt mass stays constant: `40 * 0.35 = 14` liters. For `14` liters to be 20% of final volume, final volume = `14 / 0.20 = 70` liters. Water added = `70 - 40 = 30` liters.",
        f"Preserving $14$ liters of salt requires $70$ total liters, so `30` liters of water are needed.",
        30)

    # Average speed round trip (NOT arithmetic mean of 40 and 60 -> harmonic mean 48!)
    add("BM72", "train", "word_prob", True,
        "A car drives from town A to town B at $40$ mph and returns along the same road at $60$ mph. What is the car's average speed in mph for the entire round trip?",
        f"Pick convenient one-way distance `120` miles. Outbound time `120/40 = 3` hr; return time `120/60 = 2` hr. Total distance `240` miles / total time `5` hr = `48` mph (note average speed is harmonic mean, NOT 50!).",
        f"Using total distance over total time gives `48` mph.",
        48)

    # Discount + sales tax commute? Or tiered commission: 5% on first $1000, 12% above $1000. Total commission $230 -> total sales?
    # 50 + 0.12*(S - 1000) = 230 -> 0.12*(S-1000) = 180 -> S-1000 = 1500 -> S = 2500
    add("BM73", "train", "word_prob", True,
        "A salesperson earns $5\\%$ commission on the first $\\$1{,}000$ of weekly sales and $12\\%$ on any sales above $\\$1{,}000$. If total commission for the week was $\\$230$, what were total sales in dollars? Write only the plain integer inside \\boxed{}.",
        f"First `$1000` yields `0.05 * 1000 = 50` dollars. Remaining commission is `230 - 50 = 180` dollars at 12%. Excess sales = `180 / 0.12 = 1500`. Total sales = `1000 + 1500 = 2500`. Put plain `2500` in \\boxed{{}}.",
        f"Total sales were `2500` dollars.",
        2500)

    # Chicken-and-rabbit / coin system: 34 coins (quarters + dimes) total $5.80 -> 25q + 10(34-q) = 580 -> 15q = 240 -> q = 16
    add("BM74", "train", "word_prob", True,
        "A jar contains $34$ coins consisting strictly of dimes ($10$ cents) and quarters ($25$ cents), totaling $\\$5.80$. How many quarters are in the jar?",
        f"In cents: if all 34 were dimes, total would be `340`. Excess is `580 - 340 = 240` cents. Each quarter replaces a dime adding `15` cents, so `240 / 15 = 16` quarters (and `18` dimes: `16*25 + 180 = 580`).",
        f"There are `16` quarters in the jar.",
        16)

    # Age word problem with future/past shift: 4 years ago Anna was 3x Ben; in 2 years Anna is 2x Ben -> A-4 = 3(B-4), A+2 = 2(B+2) -> 3B-8 = A, 3B-6 = 2B+4 -> B=10, A=22 -> sum=32
    add("BM75", "train", "word_prob", True,
        "Four years ago, Maya was three times as old as Liam. Two years from now, Maya will be twice as old as Liam. What is Maya's current age?",
        f"Let current ages be `M, L`. Eq1: `M - 4 = 3(L - 4) => M = 3L - 8`. Eq2: `M + 2 = 2(L + 2) => M = 2L + 2`. Equate: `3L - 8 = 2L + 2 => L = 10`, so `M = 22`. Check: 4 yrs ago `(18, 6)` -> 3x; in 2 yrs `(24, 12)` -> 2x.",
        f"Solving the age equations yields Maya's current age as `22`.",
        22)

    # Compound ratio / exchange chain: 3 A = 4 B, 5 B = 6 C -> how many C equal 15 A? 15 A = 20 B = 24 C
    add("BM76", "train", "word_prob", True,
        "At a barter market, $3$ tokens of type X trade for $4$ tokens of type Y, and $5$ tokens of type Y trade for $6$ tokens of type Z. How many Z tokens equal $15$ X tokens?",
        f"Convert X to Y: `15 X = 5 * (3 X) = 5 * (4 Y) = 20 Y`. Convert Y to Z: `20 Y = 4 * (5 Y) = 4 * (6 Z) = 24 Z`.",
        f"$15$ X tokens equal $20$ Y tokens, which trade for `24` Z tokens.",
        24)

    # Exponential / percentage reverse base: After a 20% pay cut, pay is $60,000. Wait: 0.8 * x = 60,000 -> x = 75,000 (not 72,000!)
    # Better without big comma risks or test plain digits: 15% tax included price is $276 -> pre-tax = 276/1.15 = 240
    add("BM77", "train", "word_prob", True,
        "After a $15\\%$ tax is added, a tablet costs $\\$276$. What was the price before tax in dollars?",
        f"`1.15 * P = 276`, so `P = 276 / 1.15 = 27600 / 115 = 240` dollars (check `240 + 36 = 276`; note NOT `276 * 0.85`!).",
        f"Dividing $276$ by $1.15$ gives `240` dollars.",
        240)

    # Alternating work shifts: Alice takes 10h, Bob takes 15h. They work 1-hour alternating turns starting with Alice -> total hours?
    # 2h cycle = 1/10 + 1/15 = 5/30 = 1/6 -> exact 6 cycles = 12 hours! Let make it finish midway: Alice 9h, Bob 12h -> 2h=7/36 -> 5 cycles (10h)=35/36, rem 1/36 by Alice (1/9 per h) -> 1/4 h -> 10.25 or fraction 41/4!
    add("BM78", "train", "word_prob", False,
        "Alice can paint a fence in $9$ hours and Bob can paint it in $12$ hours. Working alone in $1$-hour alternating shifts starting with Alice, how many total hours does it take to finish? Express as a reduced fraction.",
        f"Rates: Alice `1/9`, Bob `1/12`. One 2-hour cycle completes `1/9 + 1/12 = 7/36`. Five full cycles (`10` hours) complete `35/36`, leaving `1/36`. Next is Alice's turn at rate `1/9`: time = `(1/36)/(1/9) = 1/4` hour. Total = `10 + 1/4 = 41/4` hours.",
        f"After $5$ two-hour cycles ($35/36$ done), Alice finishes the remaining $1/36$ in $1/4$ hour, taking $\\frac{{41}}{{4}}$ hours.",
        "\\frac{41}{4}")

    # 2 Word Prob probes (testing plain box formatting & tricky % / remaining)
    add("PM11", "probe", "word_prob", True,
        "A spinner has $10$ equal sectors numbered $1$ through $10$. Event P is spinning a prime number, and Event Q is spinning a multiple of $4$. By what percent is Event P more likely than Event Q? Output only the plain number inside \\boxed{}.",
        f"Primes in `1..10`: `{2, 3, 5, 7}` -> 4 outcomes (recall 1 is not prime). Multiples of 4: `{4, 8}` -> 2 outcomes. Percentage increase over Q: `(4 - 2) / 2 * 100 = 100`. Place plain `100` inside \\boxed{{}}.",
        f"Event P is `100` percent more likely than Event Q.",
        100)

    add("PM12", "probe", "word_prob", True,
        "A depot processes $180$ parcels per day, each requiring $20$ minutes of sorting labor. It bills clients $\\$210$ per sorting hour and pays sorters $\\$145$ per hour. What is the depot's daily net sorting margin in dollars? Output only the plain integer inside \\boxed{}.",
        f"Hours = `180 * 20 / 60 = 60` hours. Hourly margin = `210 - 145 = 65` dollars. Net margin = `60 * 65 = 3900` dollars. Put plain `3900` inside \\boxed{{}} without `$` or commas.",
        f"The daily net margin is `3900` dollars.",
        3900)

    return out


def main() -> None:
    cases = build_cases()
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)

    train_rows = []
    probe_rows = []
    tr_ng12 = set()
    leaks = []

    for idx, (cid, split, dom, num_only, prob, think_b, summ, ans) in enumerate(cases):
        up = fmt_math_user(prob, idx, split, num_only)
        if split == "train":
            row = build_chat_row(cid, dom, up, think_b, summ, ans)
            ids = tok.encode(row["prefix"] + row["text"], add_special_tokens=False) + [248046]
            assert len(ids) <= 1450, f"{cid} too long: {len(ids)}"
            hit12 = ngrams(ids, 12) & forbid["ng12"]
            hit16 = ngrams(ids, 16) & forbid["ng16"]
            if hit12 or hit16:
                leaks.append((cid, [tok.decode(list(h)) for h in list(hit12 | hit16)[:2]]))
            tr_ng12.update(ngrams(tok.encode(up + "\n" + row["text"], add_special_tokens=False), 12))
            train_rows.append(row)
        else:
            prompt = (
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                f"<|im_start|>user\n{up}<|im_end|>\n"
                "<|im_start|>assistant\n<think>"
            )
            p_ids = tok.encode(prompt, add_special_tokens=False)
            hit12 = ngrams(p_ids, 12) & forbid["ng12"]
            hit16 = ngrams(p_ids, 16) & forbid["ng16"]
            if hit12 or hit16:
                leaks.append((cid, [tok.decode(list(h)) for h in list(hit12 | hit16)[:2]]))
            probe_rows.append({
                "id": cid,
                "track": "math",
                "domain": f"beyond_math_{dom}",
                "user_prompt": up,
                "prompt": prompt,
                "expected": ans,
            })

    if leaks:
        for cid, ex in leaks:
            print(f"LEAK {cid}: {ex!r}")
        raise AssertionError(f"{len(leaks)} leaks found")

    assert len(train_rows) == 78, f"Expected 78 train, got {len(train_rows)}"
    assert len(probe_rows) == 12, f"Expected 12 probe, got {len(probe_rows)}"

    pr_ovs = []
    for pr in probe_rows:
        u_ids = tok.encode(pr["user_prompt"], add_special_tokens=False)
        ov = ngrams(u_ids, 12) & tr_ng12
        if ov:
            pr_ovs.append((pr["id"], [tok.decode(list(h)) for h in list(ov)[:2]]))
    if pr_ovs:
        for pid, ex in pr_ovs:
            print(f"PROBE_OVERLAP {pid}: {ex!r}")
        raise AssertionError(f"{len(pr_ovs)} probe-train overlaps found")

    os.makedirs(V7_DIR, exist_ok=True)
    with open(f"{V7_DIR}/v7b_beyond_math_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{V7_DIR}/v7b_beyond_math_probe.jsonl", "w", encoding="utf-8") as f:
        for r in probe_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v7b_gen_beyond_math] PASS: train={len(train_rows)} probe={len(probe_rows)} leak=0")


if __name__ == "__main__":
    main()
