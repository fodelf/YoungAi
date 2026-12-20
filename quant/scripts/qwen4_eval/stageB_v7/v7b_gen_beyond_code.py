#!/usr/bin/env python3
"""Generate strictly zero-leakage Beyond-FP Python execution traces (95 train + 15 held-out probe)."""
import ast
import json
import os
import random
from v7_common import HF_DIR, V7_DIR, load_forbidden, load_qwen4_tokenizer, ngrams


def exec_func(code: str, call_args: str):
    ns = {}
    exec(code, ns)
    fn = ns["f"]
    args = eval(f"({call_args},)", {"__builtins__": {}}, {})
    return fn(*args)


def fmt_code_user(code: str, call_args: str, variant: int, split: str) -> str:
    if split == "probe":
        if variant % 2 == 0:
            lead = (
                "Trace `f` deterministically on the input below, paying close attention to "
                "mutation while iterating, title-casing, strip charsets, slice bounds, and floor division. "
                "Report the final assertion in [ANSWER] and [/ANSWER] tags:"
            )
        else:
            lead = (
                "Compute the exact literal returned by `f` on this call and wrap "
                "assert f(...) == <literal> inside ANSWER tags below:"
            )
    elif variant % 3 == 0:
        lead = (
            "Evaluate the Python function `f` below step by step, "
            "tracking character cases, slice bounds, index shifts on mutation, and loop termination, then output "
            "the assertion with the simplified literal inside `[ANSWER]` and `[/ANSWER]`."
        )
    elif variant % 3 == 1:
        lead = (
            "Determine the exact Python return value for `f` on the call shown below. "
            "Use no unevaluated expressions—put the final assertion inside `[ANSWER]`...`[/ANSWER]`."
        )
    else:
        lead = (
            "Run through this Python function carefully line by line and present "
            "`assert f(...) == <literal>` wrapped in `[ANSWER]` and `[/ANSWER]`."
        )
    return (
        f"{lead}\n\n"
        "[PYTHON]\n"
        f"{code.strip()}\n"
        f"assert f({call_args}) == ??\n"
        "[/PYTHON]"
    )


def build_chat_row(user_prompt: str, think_body: str, call_args: str, expected_repr: str, ans_note: str) -> dict:
    prefix = (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )
    text = (
        f"{think_body.strip()}</think>\n"
        f"{ans_note.strip()}\n\n"
        "[ANSWER]\n"
        f"assert f({call_args}) == {expected_repr}\n"
        "[/ANSWER]"
    )
    return {"prefix": prefix, "text": text, "eos": True}


def trace_title_rule(s: str) -> str:
    steps = []
    prev_cased = False
    out = []
    for i, ch in enumerate(s):
        cased = ch.isalpha()
        if cased:
            new_ch = ch.lower() if prev_cased else ch.upper()
            rule = "prev_cased=True->lower" if prev_cased else "prev_cased=False->upper"
            prev_cased = True
        else:
            new_ch = ch
            rule = "uncased->keep,prev_cased=False"
            prev_cased = False
        out.append(new_ch)
        if i < 18 or ch != new_ch or not cased:
            steps.append(f"{i}:{ch!r}->{new_ch!r}({rule})")
    joined = "".join(out)
    assert joined == s.title()
    return f"Apply Python str.title() rule left-to-right (uppercase after uncased, lowercase after cased): {', '.join(steps)} => {joined!r}."


def raw_cases():
    # Each entry: (cid, split, category, code, call_args, custom_tracer_fn)
    cases = []

    def add(cid, split, cat, code, call_args, tracer):
        val = exec_func(code, call_args)
        cases.append((cid, split, cat, code, call_args, val, tracer(code, call_args, val)))

    # === 1. .title() & .istitle() traps (10 train + 2 probe) ===
    title_train = [
        ("BC01", "def f(s):\n    return s.title().replace('_', ':')", "'apiKey_v4_node-7b'",
         lambda c, a, v: trace_title_rule("apiKey_v4_node-7b") + f" Then replace '_' with ':' -> {v!r}."),
        ("BC02", "def f(s):\n    return [w for w in s.split('/') if w.istitle()]", "'Auth/v2Token/User9/Pdf'",
         lambda c, a, v: "Check w.istitle() on each token split by '/': 'Auth'->True, 'v2Token'->False (starts lower), 'User9'->True ('U' after non-cased start, 'ser' lower after cased, '9' uncased), 'Pdf'->True => " + repr(v)),
        ("BC03", "def f(s):\n    return s.title() if not s.istitle() else s.swapcase()", "'7days_oldFile 3dogs'",
         lambda c, a, v: "First s.istitle() is False ('d' lower after uncased '7'). " + trace_title_rule("7days_oldFile 3dogs")),
        ("BC04", "def f(s):\n    return s.title()", "'don\\'t_stop_9pm'",
         lambda c, a, v: trace_title_rule("don't_stop_9pm") + " Note apostrophe is uncased so 't' becomes 'T'."),
        ("BC05", "def f(words):\n    return {w: w.istitle() for w in words}", "['Item5', 'McLeod', 'X', '9A', 'b4C']",
         lambda c, a, v: "Check istitle() rules: 'Item5'->True (digit follows lowercase validly), 'McLeod'->False ('L' upper follows cased 'c'), 'X'->True, '9A'->True ('A' upper follows uncased '9'), 'b4C'->False ('b' lower starts uncased) => " + repr(v)),
        ("BC06", "def f(s):\n    t = s.title()\n    return (t, t.istitle())", "'myID_k8-fix'",
         lambda c, a, v: trace_title_rule("myID_k8-fix") + f" Since t came from .title() and has cased chars, t.istitle() is True => {v!r}."),
        ("BC07", "def f(s):\n    return '-'.join(p.title() for p in s.split('.'))", "'v1beta.HTTPServer.err2Code'",
         lambda c, a, v: "Split on '.': ['v1beta','HTTPServer','err2Code']. .title() lowercases letters immediately after letters: 'V1Beta', 'Httpserver', 'Err2Code'. Joined with '-' => " + repr(v)),
        ("BC08", "def f(s):\n    return sum(1 for ch in s.title() if ch.isupper())", "'a1b2cDE3fg_h'",
         lambda c, a, v: trace_title_rule("a1b2cDE3fg_h") + f" Count uppercase letters in result => {v}."),
        ("BC09", "def f(s):\n    return s.capitalize() + '|' + s.title()", "'twoWords_4U'",
         lambda c, a, v: "s.capitalize() only uppercases index 0 and lowercases the rest -> 'Twowords_4u'. " + trace_title_rule("twoWords_4U") + f" Concatenated => {v!r}."),
        ("BC10", "def f(s):\n    return [s.title(), s.istitle()]", "'Port_8080_Http'",
         lambda c, a, v: "'Port_8080_Http' has 'P' after uncased start, 'ort' lower, '_' uncased, digits uncased, '_' uncased, 'H' after '_', 'ttp' lower -> istitle() is True! And title() gives 'Port_8080_Http' => " + repr(v)),
    ]
    for cid, code, ca, tr in title_train:
        add(cid, "train", "title", code, ca, tr)

    title_probe = [
        ("PB01", "def f(raw_str):\n    return (raw_str.title().replace(' ', '_'), raw_str.istitle())", "'jsonParser 4core_v2test'",
         lambda c, a, v: "Initial istitle() is False ('j' lower). " + trace_title_rule("jsonParser 4core_v2test") + f" Replacing spaces with '_' yields {v!r}."),
        ("PB02", "def f(entries):\n    return [x for x in entries if not x.istitle()]", "['Doc7', 'PyTorch', '3Alpha', 'x_Y']",
         lambda c, a, v: "istitle() checks: 'Doc7'->True (digit after cased is fine), 'PyTorch'->False ('T' upper after cased 'y'), '3Alpha'->True ('A' upper after uncased '3'), 'x_Y'->False ('x' lower after start). Filter False => " + repr(v)),
    ]
    for cid, code, ca, tr in title_probe:
        add(cid, "probe", "title", code, ca, tr)

    # === 2. strip/lstrip/rstrip char-set vs removeprefix/removesuffix & non-mutation (12 train + 2 probe) ===
    strip_train = [
        ("BC11", "def f(s):\n    a = s.removeprefix('log-')\n    b = s.removesuffix('.bak')\n    return (a, b)", "'log-log-db.bak'",
         lambda c, a, v: "Critical: both calls operate on original s='log-log-db.bak' (strings are immutable). a strips ONE prefix 'log-' -> 'log-db.bak'. b strips ONE suffix '.bak' from original s -> 'log-log-db' => " + repr(v)),
        ("BC12", "def f(s, cut):\n    return s.lstrip(cut) + '/' + s.rstrip(cut)", "'abab-mid-baba', 'ab'",
         lambda c, a, v: "lstrip('ab') removes all leading chars in {'a','b'} -> '-mid-baba'. rstrip('ab') removes all trailing chars in {'a','b'} -> 'abab-mid-'. Joined with '/' => " + repr(v)),
        ("BC13", "def f(s):\n    return s.strip('xy01')", "'01xycore1y0'",
         lambda c, a, v: "strip('xy01') treats 'xy01' as a character set {'x','y','0','1'}. Leading '0','1','x','y' stop at 'c'; trailing '0','y','1' stop at 'e' => " + repr(v)),
        ("BC14", "def f(path):\n    p = path.removesuffix('.gz').removesuffix('.tar')\n    return p.lstrip('./')", "'./repo.tar.gz'",
         lambda c, a, v: "Chained: './repo.tar.gz'.removesuffix('.gz') -> './repo.tar', then .removesuffix('.tar') -> './repo'. Then .lstrip('./') removes '.' and '/' chars from left -> 'repo' => " + repr(v)),
        ("BC15", "def f(s):\n    return s.rstrip('ab') + '|' + s.removesuffix('ab')", "'cabaa', 'ab'" if False else "'cabaa'",
         lambda c, a, v: "rstrip('ab') strips any trailing 'a' or 'b': 'baa' stripped -> 'c'. removesuffix('ab') checks exact suffix 'ab'; 'cabaa' ends in 'aa' != 'ab', so unchanged 'cabaa' => " + repr(v)),
        ("BC16", "def f(s, pre):\n    while s.startswith(pre):\n        s = s[len(pre):]\n    return s + '!'", "'prepretextpre', 'pre'",
         lambda c, a, v: "While loop removes prefix 'pre' repeatedly: 'pretextpre' -> 'textpre', stops because trailing 'pre' is not at start. Append '!' => " + repr(v)),
        ("BC17", "def f(s):\n    return (s.strip('[]()'), s.removeprefix('['))", "'[[(val)]]'",
         lambda c, a, v: "strip('[]()') removes all '[',']','(',')' from both ends -> 'val'. removeprefix('[') removes only ONE leading '[' from original s -> '[(val)]]' => " + repr(v)),
        ("BC18", "def f(s):\n    if s.endswith(('txt', 'md')):\n        return s.rsplit('.', 1)[0]\n    return s.upper()", "'notes.v2.md'",
         lambda c, a, v: "endswith(('txt','md')) checks tuple of suffixes: '.md' ends with 'md' (True). rsplit('.', 1) splits once from right: ['notes.v2', 'md'][0] => " + repr(v)),
        ("BC19", "def f(s):\n    return s.lstrip('re-')", "'re-read-me'",
         lambda c, a, v: "lstrip('re-') strips ANY character in {'r','e','-'}, NOT just the substring 're-': index 0 'r', 1 'e', 2 '-', 3 'r', 4 'e' are all stripped, stopping at 'a'! Result: 'ad-me' => " + repr(v)),
        ("BC20", "def f(s):\n    s.strip('*')\n    return s.replace('*', '', 2)", "'**a*b*c**'",
         lambda c, a, v: "s.strip('*') return value is discarded; strings are immutable so s stays '**a*b*c**'. replace('*', '', 2) removes only the first 2 '*' characters => " + repr(v)),
        ("BC21", "def f(s):\n    return s.startswith(('ab', 'ac'), 2, 5)", "'zzacd_ef'",
         lambda c, a, v: "Slice s[2:5] is 'acd'. Does 'acd' start with 'ab' or 'ac'? Yes ('ac') => True."),
        ("BC22", "def f(s):\n    return s.endswith(('x', 'yz'), 1, 6)", "'pabcyz99'",
         lambda c, a, v: "Slice s[1:6] is 'abcyz'. Does 'abcyz' end with 'x' or 'yz'? Yes ('yz') => True."),
    ]
    for cid, code, ca, tr in strip_train:
        add(cid, "train", "strip", code, ca, tr)

    strip_probe = [
        ("PB03", "def f(line_txt):\n    return (line_txt.lstrip('un-'), line_txt.removeprefix('un-'))", "'un-undo-item'",
         lambda c, a, v: "lstrip('un-') strips char set {'u','n','-'}: indexes 0..4 ('un-un') are all in {'u','n','-'}, stopping at 'd' -> 'do-item'. removeprefix('un-') removes exact 'un-' once -> 'undo-item' => " + repr(v)),
        ("PB04", "def f(tag_str):\n    left_v = tag_str.removeprefix('old_')\n    right_v = tag_str.rstrip('_12')\n    return left_v + '::' + right_v", "'old_rec_211'",
         lambda c, a, v: "Both left_v and right_v use original tag_str='old_rec_211'. left_v='rec_211'; right_v strips trailing chars in {'_','1','2'} -> 'old_rec' => " + repr(v)),
    ]
    for cid, code, ca, tr in strip_probe:
        add(cid, "probe", "strip", code, ca, tr)

    # === 3. split / rsplit / partition / replace / join traps (14 train + 2 probe) ===
    split_train = [
        ("BC23", "def f(s):\n    return '|'.join(s.split(':')) + '#' + '|'.join(s.split())", "'a::b  c'",
         lambda c, a, v: "s.split(':') preserves empty string between '::' -> ['a','','b  c'], joined by '|' -> 'a||b  c'. s.split() with no arg splits on whitespace runs -> ['a::b','c'], joined by '|' -> 'a::b|c' => " + repr(v)),
        ("BC24", "def f(s, k):\n    return s.rsplit('::', k)", "'m::n::p::q::r', 2",
         lambda c, a, v: "rsplit('::', 2) makes at most 2 splits starting from the RIGHT end, keeping remainder on left: ['m::n::p', 'q', 'r'] => " + repr(v)),
        ("BC25", "def f(s):\n    a, sep, b = s.partition('==')\n    x, y, z = a.rpartition(':')\n    return [x, z, b]", "'ns:key:sub==v1==v2'",
         lambda c, a, v: "partition splits at FIRST '==': a='ns:key:sub', sep='==', b='v1==v2'. a.rpartition(':') splits at LAST ':': x='ns:key', y=':', z='sub' => " + repr(v)),
        ("BC26", "def f(s):\n    return list(s.rpartition('??'))", "'only_left'",
         lambda c, a, v: "When separator is not found, rpartition returns ('', '', s) (empty strings FIRST, unlike partition which puts them LAST!) => " + repr(v)),
        ("BC27", "def f(s):\n    return s.replace('aba', 'X')", "'abababa'",
         lambda c, a, v: "str.replace scans non-overlapping left-to-right: indices 0..2 'aba'->'X', remaining 'baba' matches 'aba' at 4..6 -> 'X', leaving index 3 'b' -> 'XbX' => " + repr(v)),
        ("BC28", "def f(s):\n    return ' '.join('  p   q\\t\\nr  '.split(' '))", "'ignored'",
         lambda c, a, v: "Note f ignores s! '  p   q\\t\\nr  '.split(' ') splits on every single ASCII space: ['','','p','','','q\\t\\nr','',''], then ' '.join reconstructs the exact original string! => " + repr(v)),
        ("BC29", "def f(s):\n    p = s.split('-', 2)\n    return [len(p), p[-1]]", "'w-x-y-z'",
         lambda c, a, v: "split('-', 2) makes 2 splits from left -> ['w', 'x', 'y-z'], len=3, last='y-z' => " + repr(v)),
        ("BC30", "def f(s):\n    return [ln.strip() for ln in s.splitlines(True)]", "'L1\\n\\nL2\\r\\n'",
         lambda c, a, v: "splitlines(True) keeps line endings: ['L1\\n', '\\n', 'L2\\r\\n']. .strip() strips whitespace including \\n and \\r => " + repr(v)),
        ("BC31", "def f(s):\n    t = s.translate(str.maketrans({'a': '1', 'b': None, 'c': '33'}))\n    return t", "'cabac'",
         lambda c, a, v: "maketrans deletes 'b' (mapped to None), maps 'a'->'1', 'c'->'33': 'c'->'33', 'a'->'1', 'b'->'', 'a'->'1', 'c'->'33' => " + repr(v)),
        ("BC32", "def f(s, sep):\n    chunks = [c if c else '*' for c in s.split(sep)]\n    return '.'.join(chunks[::-1])", "'/usr//bin/'",
         lambda c, a, v: "With s='/usr//bin/' wait check call_args" if False else f"Split on '/' preserves leading/consecutive/trailing empties -> {exec_func(c, a)!r}."),
        ("BC33", "def f(s):\n    return s.split(',', 0)", "'k1,k2,k3'",
         lambda c, a, v: "maxsplit=0 performs zero splits and returns single-element list [s] => " + repr(v)),
        ("BC34", "def f(a, b):\n    left, mid, right = a.partition(b)\n    return right + mid + left if mid else a[::-1]", "'top->mid->bot', '->'",
         lambda c, a, v: "partition at FIRST '->': left='top', mid='->', right='mid->bot'. right+mid+left = 'mid->bot->top' => " + repr(v)),
        ("BC35", "def f(s):\n    return s.replace('', '-')", "'abc'",
         lambda c, a, v: "replace('', '-') inserts '-' before every char AND at the end (len+1 empty matches): '-a-b-c-' => " + repr(v)),
        ("BC36", "def f(s):\n    parts = s.rsplit(',', 1)\n    return parts[0].replace(',', '+') + ':' + parts[1]", "'x1,y2,z3,w4'",
         lambda c, a, v: "rsplit(',', 1) -> ['x1,y2,z3', 'w4']. Replace ',' with '+' in parts[0] -> 'x1+y2+z3:w4' => " + repr(v)),
    ]
    # fix BC32 call_args cleanly
    split_train[9] = ("BC32", "def f(s, sep):\n    chunks = [c if c else '*' for c in s.split(sep)]\n    return '.'.join(chunks[::-1])", "'/usr//bin/', '/'",
                      lambda c, a, v: "Split '/usr//bin/' on '/': ['', 'usr', '', 'bin', '']. Map '' to '*' -> ['*','usr','*','bin','*']. Reverse and join with '.' => " + repr(v))
    for cid, code, ca, tr in split_train:
        add(cid, "train", "split", code, ca, tr)

    split_probe = [
        ("PB05", "def f(word_seq):\n    return word_seq.replace('nan', 'Z').rsplit('Z', 1)", "'banana_nan'",
         lambda c, a, v: "Replace non-overlapping left-to-right: 'ba' + 'nan'->'Z' + 'a_' + 'nan'->'Z' = 'baZa_Z'. Notice NOT 'banan' after first! Then rsplit('Z', 1) -> ['baZa_', ''] => " + repr(v)),
        ("PB06", "def f(label_txt):\n    head_p, sep_p, tail_p = label_txt.rpartition('##')\n    return (head_p, tail_p) if sep_p else ('MISSING', label_txt)", "'alpha_only'",
         lambda c, a, v: "rpartition not found returns ('', '', label_txt), so sep_p='' (falsy) => ('MISSING', 'alpha_only') => " + repr(v)),
    ]
    for cid, code, ca, tr in strip_probe[:0] + split_probe:
        add(cid, "probe", "split", code, ca, tr)

    # === 4. Mutating lists, aliasing, iterating-while-mutating traps (16 train + 3 probe) ===
    mut_train = [
        ("BC37", "def f(seq):\n    arr = list(seq)\n    for ch in arr:\n        if ch.isdigit():\n            arr.remove(ch)\n    return ''.join(arr)", "'a12b34c'",
         lambda c, a, v: "Mutating arr DURING `for ch in arr` advances internal index by +1 while removing shifts elements left! Step 0:'a'(keep); 1:'1'(remove,'2' shifts to 1->SKIPPED); new 1:'2'->idx 2 is 'b'; idx 3 is '3'(remove,'4' shifts to 3->SKIPPED); next 'c'. Result keeps '2' and '4' => " + repr(v)),
        ("BC38", "def f(xs):\n    a = xs\n    b = xs[:]\n    a.append(a.pop(1))\n    b.insert(1, 99)\n    return (xs, b)", "[14, 27, 35, 42]",
         lambda c, a, v: "a aliases xs; b is a shallow copy. a.pop(1) removes 27 leaving [14,35,42], appended -> xs=[14,35,42,27]. b=[14,27,35,42] gets 99 inserted at index 1 -> [14,99,27,35,42] => " + repr(v)),
        ("BC39", "def f(rows):\n    grid = [rows[:] for _ in range(2)]\n    grid[0][1] = 88\n    return grid", "[12, 23, 34]",
         lambda c, a, v: "List comprehension creates TWO independent slice copies `[rows[:]]`, so modifying grid[0][1]=88 does NOT affect grid[1] => " + repr(v)),
        ("BC40", "def f(vals):\n    mat = [vals] * 2\n    mat[0][0] = 77\n    return mat", "[19, 28]",
         lambda c, a, v: "`[vals] * 2` creates TWO references to the SAME inner list object! Setting mat[0][0]=77 mutates mat[1][0] too => " + repr(v)),
        ("BC41", "def f(nums):\n    cleaned = list(nums)\n    slot = 0\n    while slot < len(cleaned):\n        if cleaned[slot] < 0:\n            cleaned.pop(slot)\n        else:\n            slot += 1\n    return cleaned", "[14, -7, -3, 22, -9, 15]",
         lambda c, a, v: "Since `pop(slot)` runs WITHOUT incrementing `slot`, consecutive negative numbers (-7, -3, -9) are NOT skipped; only non-negatives advance `slot` => " + repr(v)),
        ("BC42", "def f(xs):\n    buf = list(xs)\n    del buf[1::2]\n    buf.insert(1, buf.pop())\n    return buf", "[15, 29, 43, 57, 71]",
         lambda c, a, v: "Start [15,29,43,57,71]. `del buf[1::2]` deletes indices 1 (29) and 3 (57) -> [15,43,71]. `buf.pop()` removes 71 -> [15,43], then `insert(1, 71)` -> [15,71,43] => " + repr(v)),
        ("BC43", "def f(word):\n    chars = list(word)\n    scan = 0\n    while scan < len(chars):\n        if chars[scan] in 'aeiou':\n            chars.insert(scan, '*')\n            scan += 2\n        else:\n            scan += 1\n    return ''.join(chars)", "'idea'",
         lambda c, a, v: "Track scan index step-by-step: scan=0('i' vowel)->insert '*' at 0 ['*','i','d','e','a'], scan=2('d' cons)->scan=3('e' vowel)->insert '*' at 3, scan=5('a' vowel)->insert '*' at 5, scan=7==len -> stop => " + repr(v)),
        ("BC44", "def f(xs, lim):\n    q = list(xs)\n    seen = []\n    while q:\n        cur = q.pop(0)\n        seen.append(cur)\n        if cur >= lim:\n            q.append(cur - 6)\n    return seen", "[17, 4, 13], 10",
         lambda c, a, v: "FIFO queue trace: pop 17(>=10)->append 11; pop 4(<10); pop 13(>=10)->append 7; pop 11(>=10)->append 5; pop 7; pop 5. Total trace => " + repr(v)),
        ("BC45", "def f(a, b):\n    out = a[:]\n    for v in b:\n        if v in out:\n            out.remove(v)\n        else:\n            out.append(v)\n    return out", "[14, 29, 14, 38], [29, 51, 14, 62]",
         lambda c, a, v: "Note `list.remove(v)` deletes only the FIRST matching occurrence! Start [14,29,14,38]. v=29->[14,14,38]; v=51->append [14,14,38,51]; v=14->remove first 14 [14,38,51]; v=62->append [14,38,51,62] => " + repr(v)),
        ("BC46", "def f(nums):\n    s = []\n    for idx, x in enumerate(nums):\n        if idx % 2 == 0:\n            s.append(x)\n        else:\n            s.insert(0, x)\n    return s", "[13, 24, 35, 46, 57]",
         lambda c, a, v: "idx=0: append 13->[13]; idx=1: insert(0,24)->[24,13]; idx=2: append 35->[24,13,35]; idx=3: insert(0,46)->[46,24,13,35]; idx=4: append 57->[46,24,13,35,57] => " + repr(v)),
        ("BC47", "def f(xs):\n    xs = list(xs)\n    for i in range(len(xs)):\n        j = xs[i] % len(xs)\n        xs[i], xs[j] = xs[j], xs[i]\n    return xs", "[11, 22, 13, 24]",
         lambda c, a, v: "n=4. i=0: 11%4=3 swap(0,3)->[24,22,13,11]; i=1: 22%4=2 swap(1,2)->[24,13,22,11]; i=2: 22%4=2 swap(2,2)->unchanged; i=3: 11%4=3 swap(3,3)->unchanged => " + repr(v)),
        ("BC48", "def f(items, k):\n    arr = list(items)\n    out = []\n    while arr:\n        out.append(arr.pop(k % len(arr)))\n    return out", "['k1', 'k2', 'k3', 'k4'], 5",
         lambda c, a, v: "Josephus pop trace: len=4, 5%4=1 pop 'k2' -> ['k1','k3','k4']; len=3, 5%3=2 pop 'k4' -> ['k1','k3']; len=2, 5%2=1 pop 'k3' -> ['k1']; len=1, 5%1=0 pop 'k1' => " + repr(v)),
        ("BC49", "def f(d, keys):\n    s = 0\n    for k in keys:\n        d.setdefault(k, []).append(len(d))\n        s += len(d[k])\n    return (s, sorted(d.items()))", "{}, ['x', 'y', 'x', 'z']",
         lambda c, a, v: "Note `setdefault(k, [])` inserts key BEFORE `len(d)` is evaluated in `.append(len(d))`! 'x': len becomes 1, appends 1; 'y': len=2, appends 2; 'x': already present len=2, appends 2; 'z': len becomes 3, appends 3 => " + repr(v)),
        ("BC50", "def f(s):\n    st = []\n    for ch in s:\n        if st and st[-1].lower() == ch.lower() and st[-1] != ch:\n            st.pop()\n        else:\n            st.append(ch)\n    return ''.join(st)", "'abBAcCdE'",
         lambda c, a, v: "Stack reacting opposite cases of same letter: 'a'->['a']; 'b'->['a','b']; 'B' cancels 'b'->['a']; 'A' cancels 'a'->[]; 'c'->['c']; 'C' cancels 'c'->[]; 'd'->['d']; 'E'->['d','E'] => " + repr(v)),
        ("BC51", "def f(xs):\n    xs = list(xs)\n    r = []\n    while len(xs) >= 2:\n        r.append(xs.pop(0) + xs.pop())\n    if xs:\n        r.append(xs[0] * 2)\n    return r", "[12, 25, 31, 44, 58]",
         lambda c, a, v: "Iter 1: pop(0)=12 + pop()=58 -> 70; rem [25,31,44]. Iter 2: pop(0)=25 + pop()=44 -> 69; rem [31]. Leftover xs=[31] -> 31*2=62 => " + repr(v)),
        ("BC52", "def f(d1, d2):\n    out = dict(d1)\n    for k, v in d2.items():\n        out[k] = out.get(k, 0) - v\n    return sorted(out.items())", "{'m': 18, 'n': 25}, {'n': 14, 'p': 9}",
         lambda c, a, v: "Start out={'m':18,'n':25}. For 'n': 25-14=11. For 'p': 0-9=-9. Sorted items => " + repr(v)),
    ]
    for cid, code, ca, tr in mut_train:
        add(cid, "train", "mut", code, ca, tr)

    mut_probe = [
        ("PB07", "def f(in_nums):\n    work_buf = list(in_nums)\n    for val_item in work_buf:\n        if val_item < 20:\n            work_buf.remove(val_item)\n    return work_buf", "[14, 19, 32, 11, 16, 45]",
         lambda c, a, v: "Iterating over mutating `work_buf`: idx 0 gets 14(<20)->remove(14), 19 shifts to 0 and is SKIPPED! Next idx 1 reads 32(keep). idx 2 reads 11(<20)->remove(11), 16 shifts to 2 and is SKIPPED! Next idx 3 reads 45(keep). Result => " + repr(v)),
        ("PB08", "def f(orig_lst):\n    replicas = [orig_lst] * 3\n    replicas[1].append(replicas[2].pop(0))\n    return (orig_lst, len(replicas[0]))", "[17, 29, 41]",
         lambda c, a, v: "`[orig_lst]*3` aliases the same list in all 3 slots. `replicas[2].pop(0)` pops 17 -> list is [29,41]; `replicas[1].append(17)` -> [29,41,17]. len=3 => " + repr(v)),
        ("PB09", "def f(tbl_map, key_seq):\n    out_acc = []\n    for k_name in key_seq:\n        got_v = tbl_map.setdefault(k_name, len(tbl_map))\n        out_acc.append(got_v)\n    return (out_acc, len(tbl_map))", "{'a': 50}, ['b', 'a', 'b', 'c']",
         lambda c, a, v: "In Python, the argument `len(tbl_map)` evaluates left-to-right BEFORE `tbl_map.setdefault` runs. Start len=1 -> 'b':1, 'a':50, 'b':1, 'c':2 => " + repr(v)),
    ]
    for cid, code, ca, tr in mut_probe:
        add(cid, "probe", "mut", code, ca, tr)

    # === 5. Slicing, indexing, run-length flush, enumerate/zip (16 train + 3 probe) ===
    slice_train = [
        ("BC53", "def f(s, k):\n    k = k % len(s)\n    return s[-k:] + s[:-k]", "'mnopqrs', 10",
         lambda c, a, v: "len('mnopqrs')=7, indices 0..6. k=10%7=3. s[-3:] = s[4:7] = 'qrs' (3 chars). s[:-3] = s[0:4] = 'mnop' (exactly 7-3=4 chars, NOT up to 5!). Joined => " + repr(v)),
        ("BC54", "def f(s):\n    return s[9:1:-2] + ':' + s[-2:-7:-2]", "'0123456789ab'",
         lambda c, a, v: "len=12. s[9:1:-2]: indices 9,7,5,3 (stops before 1) -> '9753'. s[-2:-7:-2]: -2 is idx 10('a'), -7 is idx 5('5'), steps -2 -> indices 10('a'), 8('8'), 6('6') -> 'a86' => " + repr(v)),
        ("BC55", "def f(s):\n    out = []\n    run = 1\n    for i in range(1, len(s) + 1):\n        if i < len(s) and s[i] == s[i - 1]:\n            run += 1\n        else:\n            out.append(f'{s[i-1]}:{run}')\n            run = 1\n    return '|'.join(out)", "'xxxyzzw'",
         lambda c, a, v: "Important: loop range goes up to `len(s)` inclusive (i=1..7), so at i=7 `i < len(s)` is False and the `else` branch DOES flush the final char `s[6]='w'` with run=1! Runs: x:3, y:1, z:2, w:1 => " + repr(v)),
        ("BC56", "def f(a, b):\n    return [x * 100 + y for x, y in zip(a[::-2], b[1:])]", "[14, 29, 31, 47, 53, 68, 72], [83, 94, 41]",
         lambda c, a, v: "a[::-2] = [72,53,31,14] (len 4). b[1:] = [94,41] (len 2). zip stops at shorter len 2: (72,94)->7294, (53,41)->5341 => " + repr(v)),
        ("BC57", "def f(s):\n    return s[-100:3] + '|' + s[10:2:-1]", "'abcdefgh'",
         lambda c, a, v: "Out-of-bounds slicing clamps safely: len=8, s[-100:3] = s[0:3] = 'abc'. s[10:2:-1] clamps start 10 to 7, stepping -1 down to idx 3 -> 'hgfed' => " + repr(v)),
        ("BC58", "def f(xs):\n    return [xs[i] - xs[-i-1] for i in range(len(xs) // 2)]", "[19, 34, 27, 15, 22]",
         lambda c, a, v: "len=5, 5//2=2 (i=0,1): i=0 -> xs[0]-xs[-1] = 19-22 = -3; i=1 -> xs[1]-xs[-2] = 34-15 = 19 => " + repr(v)),
        ("BC59", "def f(s):\n    res = ''\n    for idx, ch in enumerate(s, 1):\n        res += ch.upper() if idx % 2 == 0 else ch\n    return res[::-1]", "'kvmnrt'",
         lambda c, a, v: "1-based index flips even positions 2,4,6 to upper: 'kVmNrT', reversed -> 'TrNmVk' => " + repr(v)),
        ("BC60", "def f(tbl):\n    return [row[len(tbl) - 1 - idx] for idx, row in enumerate(tbl)]", "[[14, 25, 36], [47, 58, 69], [71, 82, 93]]",
         lambda c, a, v: "Anti-diagonal: idx=0->row[2]=36, idx=1->row[1]=58, idx=2->row[0]=71 => " + repr(v)),
        ("BC61", "def f(s):\n    return s[len(s)//2:][::-1] + s[:len(s)//2][::-1]", "'pqrstuv'",
         lambda c, a, v: "len=7, half=3. s[3:]='stuv' -> reversed 'vuts'. s[:3]='pqr' -> reversed 'rqp' => " + repr(v)),
        ("BC62", "def f(a):\n    return [sum(a[max(0, i-1):i+2]) for i in range(len(a))]", "[13, 21, 17, 29]",
         lambda c, a, v: "3-window centered sum: i=0:a[0:2]=34; i=1:a[0:3]=51; i=2:a[1:4]=67; i=3:a[2:4]=46 => " + repr(v)),
        ("BC63", "def f(s, step):\n    return s[::step] + '/' + s[1::step]", "'abcdefghijk', 4",
         lambda c, a, v: "s[::4] picks 0,4,8 -> 'aei'. s[1::4] picks 1,5,9 -> 'bfj' => " + repr(v)),
        ("BC64", "def f(nums):\n    p = [0]\n    for x in nums:\n        p.append(p[-1] + x)\n    return [p[i+2] - p[i] for i in range(len(nums) - 1)]", "[14, -9, 25, 16]",
         lambda c, a, v: "Prefix sums p=[0,14,5,30,46]. Pairwise window sums p[i+2]-p[i]: 5-0=5, 30-14=16, 46-5=41 => " + repr(v)),
        ("BC65", "def f(s):\n    n = len(s)\n    return ''.join(s[i] for i in range(n) if s[i] == s[n - 1 - i])", "'abckcba'",
         lambda c, a, v: "len=7 palindrome around center -> every position satisfies s[i] == s[6-i], so all chars match => " + repr(v)),
        ("BC66", "def f(xs, k):\n    return [xs[(i + k) % len(xs)] for i in range(0, len(xs), 2)]", "[15, 28, 34, 49, 53], 3",
         lambda c, a, v: "n=5, i in {0,2,4}: (0+3)%5=3->49; (2+3)%5=0->15; (4+3)%5=2->34 => " + repr(v)),
        ("BC67", "def f(s):\n    return s[::-1][1:6:2]", "'mnopqrst'",
         lambda c, a, v: "s[::-1] = 'tsrqponm'. Slice [1:6:2] selects indices 1('s'), 3('q'), 5('o') => " + repr(v)),
        ("BC68", "def f(s):\n    rev_chars = []\n    for ptr in range(len(s) - 1, -1, -2):\n        rev_chars.append(s[ptr])\n    return ''.join(rev_chars)", "'vwxyz123'",
         lambda c, a, v: "len=8, ptr goes 7,5,3,1: s[7]='3', s[5]='1', s[3]='y', s[1]='w' => " + repr(v)),
    ]
    for cid, code, ca, tr in slice_train:
        add(cid, "train", "slice", code, ca, tr)

    slice_probe = [
        ("PB10", "def f(ring_s, shift_n):\n    r_mod = shift_n % len(ring_s)\n    return (ring_s[-r_mod:], ring_s[:-r_mod], len(ring_s[:-r_mod]))", "'wxyzabcd', 11",
         lambda c, a, v: "len('wxyzabcd')=8. r_mod=11%8=3. ring_s[-3:] = ring_s[5:8] = 'bcd' (len 3). ring_s[:-3] = ring_s[0:5] = 'wxyza' (len 8-3=5). Count length carefully! => " + repr(v)),
        ("PB11", "def f(run_txt):\n    blocks = []\n    cnt_k = 1\n    for idx_k in range(1, len(run_txt) + 1):\n        if idx_k < len(run_txt) and run_txt[idx_k] == run_txt[idx_k - 1]:\n            cnt_k += 1\n        else:\n            blocks.append(f'{cnt_k}{run_txt[idx_k-1]}')\n            cnt_k = 1\n    return '-'.join(blocks)", "'mmnnnpqqqm'",
         lambda c, a, v: "Loop idx_k goes to len(run_txt)=10 inclusive, so idx_k=10 flushes final 'm' with count 1! Runs: 2m, 3n, 1p, 3q, 1m => " + repr(v)),
        ("PB12", "def f(alpha_s):\n    return alpha_s[8:0:-3] + '|' + alpha_s[-5:-1:2]", "'abcdefghij'",
         lambda c, a, v: "len=10. alpha_s[8:0:-3]: indices 8('i'), 5('f'), 2('c') -> 'ifc'. alpha_s[-5:-1:2]: -5 is 5('f'), -1 is 9('j'), step +2 -> indices 5('f'), 7('h') -> 'fh' => " + repr(v)),
    ]
    for cid, code, ca, tr in slice_probe:
        add(cid, "probe", "slice", code, ca, tr)

    # === 6. Arithmetic (//, %, round), Sorting, Bitwise, Dict/Set, Multi-pass (19 train + 3 probe) ===
    misc_train = [
        ("BC69", "def f(pairs):\n    return [(a // b, a % b) for a, b in pairs]", "[(-17, 5), (17, -5), (-17, -5)]",
         lambda c, a, v: "Python floor division rounds toward -inf and remainder matches divisor sign: -17//5=-4 rem +3; 17//-5=-4 rem -3; -17//-5=3 rem -2 => " + repr(v)),
        ("BC70", "def f(xs):\n    return [round(x) for x in xs]", "[2.5, 3.5, -2.5, -3.5, 4.5]",
         lambda c, a, v: "Python round() uses round-half-to-even (banker's rounding): 2.5->2, 3.5->4, -2.5->-2, -3.5->-4, 4.5->4 => " + repr(v)),
        ("BC71", "def f(words):\n    return sorted(words, key=lambda w: (-len(w), w.lower(), w))", "['Go', 'rust', 'C', 'Ada', 'go']",
         lambda c, a, v: "Keys (-len, lower, exact): 'rust':(-4,'rust','rust'); 'Ada':(-3,'ada','Ada'); 'Go':(-2,'go','Go'); 'go':(-2,'go','go') ('G'<'g' in ASCII!) ; 'C':(-1,'c','C') => " + repr(v)),
        ("BC72", "def f(nums):\n    a = sorted([x for x in nums if x % 2 == 0])\n    b = sorted([x for x in nums if x % 2 != 0], reverse=True)\n    return [x + y for x, y in zip(a, b)]", "[19, 24, 15, 38, 27, 42, 31]",
         lambda c, a, v: "Evens sorted asc a=[24,38,42]. Odds sorted desc b=[31,27,19,15]. Zip shortest (len 3): 24+31=55, 38+27=65, 42+19=61 => " + repr(v)),
        ("BC73", "def f(a, b):\n    return sorted((set(a) ^ set(b)) & set(range(10, 50)))", "[12, 25, 37, 58], [25, 44, 58, 61]",
         lambda c, a, v: "Symmetric difference {12,37,44,61}, intersected with 10..49 removes 61 -> [12, 37, 44] => " + repr(v)),
        ("BC74", "def f(s):\n    seen = {}\n    for i, c in enumerate(s):\n        seen[c] = seen.get(c, 0) + (i % 3)\n    return sorted(seen.items())", "'abaac'",
         lambda c, a, v: "i=0,'a':+0->0; i=1,'b':+1->1; i=2,'a':+2->2; i=3,'a':+0->2; i=4,'c':+1->1 => " + repr(v)),
        ("BC75", "def f(n):\n    x = 1\n    for k in range(1, n + 1):\n        if k % 2 == 0:\n            x = x * 3 - 1\n        elif k == 5:\n            break\n        else:\n            x += k\n    return x", "7",
         lambda c, a, v: "k=1: x=2; k=2: x=5; k=3: x=8; k=4: x=23; k=5: break! Return 23 => " + repr(v)),
        ("BC76", "def f(xs):\n    for v in xs:\n        if v > 50:\n            return 'big'\n    else:\n        return sum(xs) - min(xs)", "[18, 24, 15, 31]",
         lambda c, a, v: "No element > 50 so `else` branch runs: sum=88, min=15, 88-15=73 => " + repr(v)),
        ("BC77", "def f(nums):\n    m = 0\n    for b in nums:\n        m ^= (1 << b)\n    return sum(i for i in range(8) if (m >> i) & 1)", "[2, 5, 2, 7, 1, 5]",
         lambda c, a, v: "Counts mod 2: 2(x2->0), 5(x2->0), 7(x1->1), 1(x1->1). Remaining bits {1, 7}, sum=8 => " + repr(v)),
        ("BC78", "def f(s):\n    depth = 0\n    for sym in s:\n        if sym == '(':\n            depth += 1\n        elif sym == ')':\n            depth -= 1\n            if depth < 0:\n                return False\n    return depth == 0", "'(()))('",
         lambda c, a, v: "depth trace: +1,+2,+1,0,-1 (<0!) -> immediately returns False! Net paren count is 0, yet balance drops below zero => " + repr(v)),
        ("BC79", "def f(mat):\n    return [[mat[r][c] + mat[c][r] for c in range(len(mat))] for r in range(len(mat))]", "[[11, 22], [35, 41]]",
         lambda c, a, v: "M + M^T: [11+11=22, 22+35=57], [35+22=57, 41+41=82] => " + repr(v)),
        ("BC80", "def f(s, shift):\n    out = []\n    for ch in s:\n        if 'A' <= ch <= 'Z':\n            out.append(chr((ord(ch) - 65 - shift) % 26 + 65))\n        else:\n            out.append(ch)\n    return ''.join(out)", "'AB-Z!', 3",
         lambda c, a, v: "'A'(0-3)%26=23->'X'; 'B'(1-3)%26=24->'Y'; '-'; 'Z'(25-3)=22->'W'; '!' => " + repr(v)),
        ("BC81", "def f(xs):\n    return any(x > 0 and x % 2 == 0 for x in xs) and not all(x > 10 for x in xs)", "[11, 14, 9, 25]",
         lambda c, a, v: "14 is >0 and even -> any() True. 9 is not >10 -> all() False -> not all() True. Both True => True."),
        ("BC82", "def f(n):\n    dp = [1, 1]\n    for i in range(2, n + 1):\n        dp.append(dp[-1] + 2 * dp[-2])\n    return dp[-1]", "5",
         lambda c, a, v: "i=2: 1+2=3; i=3: 3+2=5; i=4: 5+6=11; i=5: 11+10=21 => " + repr(v)),
        ("BC83", "def f(s):\n    return [int(x) for x in s.split(';') if x.lstrip('+-').isdigit() and int(x) < 0]", "'-14;+22;bad;-3;0;-0'",
         lambda c, a, v: "'-14'->-14(<0 yes); '+22'->22(no); 'bad'(no); '-3'->-3(<0 yes); '0'(no); '-0'->0(no) => " + repr(v)),
        ("BC84", "def f(ops):\n    v = 12\n    for op, k in ops:\n        if op == 'A': v += k\n        elif op == 'M': v *= k\n        elif op == 'D': v //= k\n        elif op == 'X': v ^= k\n    return v", "[('D', -5), ('M', -2), ('X', 9), ('A', 4)]",
         lambda c, a, v: "12//-5 = -3 (floor toward -inf!). -3*-2 = 6. 6^9 = 15 (0110^1001=1111). 15+4 = 19 => " + repr(v)),
        ("BC85", "def f(a, b):\n    return (a and b, a or b, not a)", "0, 19",
         lambda c, a, v: "Python short-circuit returns operand value, not bool! 0 is falsy -> `0 and 19` returns 0; `0 or 19` returns 19; `not 0` returns True => " + repr(v)),
        ("BC86", "def f(s):\n    d = {}\n    for c in s:\n        d[c] = d.get(c, 0) + 1\n    return ''.join(sorted(k for k, v in d.items() if v % 2 == 1))", "'mississippi'",
         lambda c, a, v: "Counts in 'mississippi': m:1, i:4, s:4, p:2. Odd counts: only 'm' => " + repr(v)),
        ("BC87", "def f(nums, k):\n    n = len(nums)\n    return max(sum(nums[i:i+k]) for i in range(n - k + 1)) - min(sum(nums[i:i+k]) for i in range(n - k + 1))", "[18, -14, 29, 11, -12, 26], 3",
         lambda c, a, v: "3-window sums: [18,-14,29]->33; [-14,29,11]->26; [29,11,-12]->28; [11,-12,26]->25. max=33, min=25, diff=8 => " + repr(v)),
        # 8 more diverse train items to reach 95 train
        ("BC88", "def f(s):\n    parts = s.rsplit('.', 2)\n    return '.'.join([p.upper() if i == 1 else p.lower() for i, p in enumerate(parts)])", "'ORG.dept.Service.Api'",
         lambda c, a, v: "rsplit('.', 2) -> ['ORG.dept', 'Service', 'Api']. Lower idx 0 & 2, upper idx 1 => " + repr(v)),
        ("BC89", "def f(xs):\n    out = []\n    for x in xs:\n        if not out or out[-1] != x:\n            out.append(x)\n    return out[::-1]", "[14, 14, 29, 29, 29, 14, 37, 37]",
         lambda c, a, v: "Deduplicate adjacent repeats -> [14, 29, 14, 37], then reverse => " + repr(v)),
        ("BC90", "def f(s):\n    return tuple(s.split('/', 1)[0].rpartition('-'))", "'dev-west-04/v2/bin'",
         lambda c, a, v: "split('/', 1)[0] -> 'dev-west-04'. rpartition('-') -> ('dev-west', '-', '04') => " + repr(v)),
        ("BC91", "def f(a):\n    return [idx for idx, val in enumerate(a) if sum(a[:idx]) == sum(a[idx+1:])]", "[14, 21, 17, 19, 16]",
         lambda c, a, v: "Check pivot sums: idx 0: 0!=73; idx 1: 14!=52; idx 2: 35==35 (19+16)! idx 3: 52!=16; idx 4: 71!=0 => " + repr(v)),
        ("BC92", "def f(k, v):\n    return dict(zip(k, v[::-1]))", "['x1', 'x2', 'x3', 'x4'], [19, 28, 37]",
         lambda c, a, v: "v[::-1]=[37,28,19] (len 3). k has len 4, zip stops at 3 ('x4' dropped) => " + repr(v)),
        ("BC93", "def f(s):\n    return round(sum(ord(c) - 96 for c in s) / len(s), 1)", "'aceg'",
         lambda c, a, v: "Values a=1, c=3, e=5, g=7; sum=16, 16/4=4.0, round(4.0, 1)=4.0 => " + repr(v)),
        ("BC94", "def f(s):\n    return s.count('aa', 1, 7)", "'baaaaaac'",
         lambda c, a, v: "Non-overlapping count in slice s[1:7]='aaaaaa' (len 6): 3 non-overlapping 'aa' substrings => " + repr(v)),
        ("BC95", "def f(xs):\n    a = sorted(xs, key=lambda t: (t % 10, -t))\n    return a", "[27, 14, 37, 24, 17]",
         lambda c, a, v: "Group by last digit asc, tie-break value desc: rem4->[24,14]; rem7->[37,27,17] => " + repr(v)),
    ]
    for cid, code, ca, tr in misc_train:
        add(cid, "train", "misc", code, ca, tr)

    misc_probe = [
        ("PB13", "def f(pair_seq):\n    return [(num_x // div_y, num_x % div_y) for num_x, div_y in pair_seq]", "[(-23, 6), (23, -6)]",
         lambda c, a, v: "-23//6 = -4 (since -24+1=-23), rem=+1; 23//-6 = -4 (since (-6)*(-4)=24), rem=-1 => " + repr(v)),
        ("PB14", "def f(num_floats):\n    return [round(item_f) for item_f in num_floats]", "[4.5, 5.5, -1.5, -2.5]",
         lambda c, a, v: "Python round-half-to-even: 4.5->4, 5.5->6, -1.5->-2, -2.5->-2 => " + repr(v)),
        ("PB15", "def f(bit_vals):\n    reg = 0\n    for elem in bit_vals:\n        if elem & 1:\n            reg = (reg << 1) | 1\n        else:\n            reg ^= 3\n    return reg", "[21, 34, 15, 28, 43]",
         lambda c, a, v: "Trace step-by-step: 21(odd):reg=1; 34(even):reg=1^3=2; 15(odd):reg=(2<<1)|1=5; 28(even):reg=5^3=6; 43(odd):reg=(6<<1)|1=13 => " + repr(v)),
    ]
    for cid, code, ca, tr in misc_probe:
        add(cid, "probe", "misc", code, ca, tr)

    return cases


def main() -> None:
    cases = raw_cases()
    tok = load_qwen4_tokenizer(HF_DIR)
    forbid = load_forbidden(tok)

    train_rows = []
    probe_rows = []
    tr_ng12 = set()
    leaks = []

    for idx, (cid, split, cat, code, call_args, val, trace_txt) in enumerate(cases):
        up = fmt_code_user(code, call_args, idx, split)
        exp_repr = repr(val)
        think_body = (
            f"Let's trace `f({call_args})` cleanly and verify the exact Python result.\n"
            f"{trace_txt}\n"
            f"Final verified return value: `{exp_repr}`."
        )
        ans_note = f"The result of executing `f({call_args})` is `{exp_repr}`."

        if split == "train":
            row = build_chat_row(up, think_body, call_args, exp_repr, ans_note)
            row["id"] = cid
            row["domain"] = f"beyond_code_{cat}"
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
                "track": "code",
                "domain": f"beyond_code_{cat}",
                "user_prompt": up,
                "prompt": prompt,
                "expected": exp_repr,
            })

    if leaks:
        for cid, ex in leaks:
            print(f"LEAK {cid}: {ex!r}")
        raise AssertionError(f"{len(leaks)} leaks found")

    assert len(train_rows) == 95, f"Expected 95 train, got {len(train_rows)}"
    assert len(probe_rows) == 15, f"Expected 15 probe, got {len(probe_rows)}"

    # Verify probe user prompts share 0 12-grams with train user/target
    for pr in probe_rows:
        u_ids = tok.encode(pr["user_prompt"], add_special_tokens=False)
        ov = ngrams(u_ids, 12) & tr_ng12
        assert not ov, f"Probe {pr['id']} overlaps train: {[tok.decode(list(h)) for h in list(ov)[:2]]}"

    os.makedirs(V7_DIR, exist_ok=True)
    tr_path = f"{V7_DIR}/v7b_beyond_code_train.jsonl"
    pr_path = f"{V7_DIR}/v7b_beyond_code_probe.jsonl"
    with open(tr_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(pr_path, "w", encoding="utf-8") as f:
        for r in probe_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[v7b_gen_beyond_code] PASS: train={len(train_rows)} probe={len(probe_rows)} leak=0")


if __name__ == "__main__":
    main()
