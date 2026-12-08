#!/usr/bin/env python3
"""Unit tests proving corpus_guard, time_guard, and Gate 1/2 reject known failure modes."""
import array
import json
import pathlib
import struct
import sys
import tempfile
import unittest

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import corpus_guard as cg  # noqa: E402
from time_guard import BudgetExceeded, BudgetGuard  # noqa: E402
from train_and_gate import (  # noqa: E402
    check_gate1,
    check_gate2,
    parse_gate1_metrics,
    parse_train_step_losses,
)


class StackGuardTests(unittest.TestCase):
    def setUp(self):
        self.ban_cjk, self.asc_re = cg.load_ban()
        self.good_th = (
            "Planning state invariants, coordinate coupling, edge cases, and boundary validation. "
            "Layout groups connect crank rotation to blade angle; test verification assertions check zero overlap. "
            + ("Structured coordinate planning note. " * 22)
            + "All design invariants verified."
        )
        self.good_row = {
            "prefix": "<｜System｜>sys<｜User｜>Create an engine visualizer<｜Assistant｜><think>",
            "text": self.good_th + "</think>Done.<｜end▁of▁sentence｜>",
            "eos": True,
        }

    def test_corpus_rejects_fences_and_bad_closures(self):
        cg.validate_row(self.good_row, 0, self.ban_cjk, self.asc_re, is_new_file=True)

        bad_fence = dict(self.good_row, text=self.good_th + "\n```python\n</think>Done.")
        with self.assertRaisesRegex(AssertionError, "code fence"):
            cg.validate_row(bad_fence, 1, self.ban_cjk, self.asc_re)

        bad_dump = dict(self.good_row, text=self.good_th + "\ndef foo(x):\n    pass</think>Done.")
        with self.assertRaisesRegex(AssertionError, "raw code dump"):
            cg.validate_row(bad_dump, 2, self.ban_cjk, self.asc_re)

        bad_hdr = dict(self.good_row, text=self.good_th + "\n### Parser</think>Done.")
        with self.assertRaisesRegex(AssertionError, "truncated heading"):
            cg.validate_row(bad_hdr, 3, self.ban_cjk, self.asc_re)

        bad_colon = dict(self.good_row, text=self.good_th + ":</think>Done.")
        with self.assertRaisesRegex(AssertionError, "hanging colon"):
            cg.validate_row(bad_colon, 4, self.ban_cjk, self.asc_re)

        bad_simp = dict(self.good_row, text=self.good_th + " keep it minimal.</think>Done.")
        with self.assertRaisesRegex(AssertionError, "simplification"):
            cg.validate_row(bad_simp, 5, self.ban_cjk, self.asc_re)

        for phrase in ("Not asked. Simplicity.", "Use simple shapes with round ends."):
            bad_simp2 = dict(self.good_row, text=self.good_th + f" {phrase}</think>Done.")
            with self.assertRaisesRegex(AssertionError, "corner-cutting"):
                cg.validate_row(bad_simp2, 5, self.ban_cjk, self.asc_re)

        bad_leak = dict(self.good_row, prefix="<｜User｜>Draw a pelican on a bicycle<｜Assistant｜><think>")
        with self.assertRaisesRegex(AssertionError, "leak"):
            cg.validate_row(bad_leak, 6, self.ban_cjk, self.asc_re)

        bad_eos = dict(self.good_row, text=self.good_th + "</think>Done.", eos=False)
        with self.assertRaisesRegex(AssertionError, "EOS"):
            cg.validate_row(bad_eos, 7, self.ban_cjk, self.asc_re)

    def test_config_and_retention_guards(self):
        good_cfg = (
            "data=run/data/train.jsonl\neval=run/data/eval.jsonl\nout=run/out\n"
            "init=/golden_r219/ckpt_f32\nvq_init=/golden_r219/ckpt_f32\n"
            "layers=0-39\nrank=128\ntopk=20\nmaxlen=1024\nexpand=0\nprobe_n=0\n"
            "lr=1.5e-5\nbudget_s=120\ndec_boost=5.0\n"
        )
        cg.validate_config(good_cfg, "/golden_r219")
        with self.assertRaisesRegex(AssertionError, "dec_boost"):
            cg.validate_config(good_cfg.replace("dec_boost=5.0", "dec_boost=1.0"), "/golden_r219")
        with self.assertRaisesRegex(AssertionError, "fitrows"):
            cg.validate_config(good_cfg.replace("run/data/train.jsonl", "fitrows/rows.jsonl"), "/golden_r219")

        with tempfile.TemporaryDirectory() as td:
            rd = pathlib.Path(td)
            (rd / "data").mkdir()
            (rd / "data/train.jsonl").write_text(json.dumps(self.good_row) + "\n" + json.dumps(self.good_row) + "\n")
            (rd / "data/eval.jsonl").write_text(json.dumps(self.good_row) + "\n")
            (rd / "data/train.cfg").write_text(good_cfg)
            (rd / "data/manifest.json").write_text(json.dumps({
                "golden_dir": "/golden_r219",
                "new_indices": [0, 1],
                "retention_indices": [],
                "new_file_indices": [0, 1],
            }))
            with self.assertRaisesRegex(AssertionError, "Retention guard"):
                cg.validate_run(rd, "/golden_r219")

    def test_gate1_and_gate2_reject_regression(self):
        r221_log = """
ds4: [ptrain] 第 0 步(起点 = init 的 ③): 留出损失 0.0000(0 题) / 训练前 64 题 0.2319 / 保持料留出 KL 0.0000
ds4: [ptrain] 第 0 步泛化留出(eval= tiny.jsonl, 1 题): 0.0602
ds4: [ptrain] 第 0 步决策位(留出 2 位): KL 0.1085, 教师给它 p 1.000
ds4: [ptrain] ★轮 1 末(本轮 20 题): 留出损失 0.0000 / 训练前 64 题 0.2264(第 0 步 0.2319) / 保持料留出 KL 0.0000★
ds4: [ptrain] ★轮 1 末泛化留出 0.0637(第 0 步 0.0602, +5.9%)★
ds4: [ptrain] 轮 1 决策位(留出 2 位): KL 0.1227(第 0 步 0.1085, +13.1%), 教师 p 1.000
"""
        m = parse_gate1_metrics(r221_log)
        ok, fails = check_gate1(m)
        self.assertFalse(ok)
        self.assertTrue(any("dec_kl drifted" in f for f in fails))

        ok_good, _ = check_gate1({
            "train_kl_e0": 0.24, "train_kl_e1": 0.21,
            "eval_kl_e0": 0.10, "eval_kl_e1": 0.101,
            "dec_kl_e0": 0.10, "dec_kl_e1": 0.102,
        })
        self.assertTrue(ok_good)

        base = {"code_judge_smin": 0.8495, "official_pel1_smin": 0.9326, "coord_smin": 0.7926,
                "pel_fence": 0.01, "pel_simpl": 0.005, "pel_te": 0.75, "pf_code_close": 0.94}
        bad_g2 = dict(base, bytes=447000000, exit_ctrl=False, pel_fence=0.08)
        ok2, _ = check_gate2(bad_g2, base)
        self.assertFalse(ok2)

        low_close = dict(base, bytes=447000000, exit_ctrl=False, pf_code_close=0.28)
        ok_low, fails_low = check_gate2(low_close, dict(base, pf_code_close=0.28), min_pf_close=0.45)
        self.assertFalse(ok_low)
        self.assertTrue(any("pf_code_close=" in f for f in fails_low))

        ok_low_dec, _ = check_gate1({
            "train_kl_e0": 0.10, "train_kl_e1": 0.095,
            "eval_kl_e0": 0.18, "eval_kl_e1": 0.181,
            "dec_kl_e0": 0.043, "dec_kl_e1": 0.049,
        })
        self.assertTrue(ok_low_dec)

        a_base = {"think_off1_b2_smin": 0.8700, "graphics_judge_smin": 0.8500}
        cand_no_gain = dict(base, bytes=447000000, exit_ctrl=False, think_off1_b2_smin=0.8705, graphics_judge_smin=0.8500)
        ok_ng, fails_ng = check_gate2(cand_no_gain, base, aesthetic_base=a_base, min_think_gain=0.0010)
        self.assertFalse(ok_ng)
        self.assertTrue(any("think_off1_b2=" in f for f in fails_ng))

        cand_gfx_drop = dict(base, bytes=447000000, exit_ctrl=False, think_off1_b2_smin=0.8720, graphics_judge_smin=0.8480)
        ok_gd, fails_gd = check_gate2(cand_gfx_drop, base, aesthetic_base=a_base, min_think_gain=0.0010)
        self.assertFalse(ok_gd)
        self.assertTrue(any("graphics_judge=" in f for f in fails_gd))

        cand_good = dict(base, bytes=447000000, exit_ctrl=False, think_off1_b2_smin=0.8715, graphics_judge_smin=0.8490)
        ok_ag, fails_ag = check_gate2(cand_good, base, aesthetic_base=a_base, min_think_gain=0.0010)
        self.assertTrue(ok_ag, fails_ag)

        ok_low_s, fails_low_s = check_gate2(dict(base, bytes=447000000, exit_ctrl=False, pel_simpl=0.025), base)
        self.assertFalse(ok_low_s)
        self.assertTrue(any("pel_simpl=" in f for f in fails_low_s))

        hi_base = dict(base, pel_simpl=0.8745)
        ok_hi_ok, fails_hi_ok = check_gate2(dict(hi_base, bytes=447000000, exit_ctrl=False, pel_simpl=0.8933), hi_base)
        self.assertTrue(ok_hi_ok, fails_hi_ok)
        ok_hi_bad, fails_hi_bad = check_gate2(dict(hi_base, bytes=447000000, exit_ctrl=False, pel_simpl=0.9050), hi_base)
        self.assertFalse(ok_hi_bad)
        self.assertTrue(any("pel_simpl=" in f for f in fails_hi_bad))

        cfg_ok = cg.validate_config(
            "init=/p/r223/ckpt_e01\nvq_init=/p/r223/ckpt_e01\ndec_boost=15.0\nlr=2.0e-5\nbudget_s=195\n"
            "layers=0-39\nrank=128\ntopk=20\nmaxlen=1024\nexpand=0\nprobe_n=0\ndata=data/train.jsonl\n",
            "/p/golden_r219", parent_ckpt="/p/r223/ckpt_e01",
        )
        self.assertEqual(cfg_ok["init"], "/p/r223/ckpt_e01")

    def test_time_guard_enforces_timeouts(self):
        with tempfile.TemporaryDirectory() as td:
            g = BudgetGuard(0.4, pathlib.Path(td) / "timing.json")
            with self.assertRaises(BudgetExceeded):
                g.run_cmd("hang", ["python3", "-c", "import time; time.sleep(5)"], stage_max_s=0.15)
            with self.assertRaises(BudgetExceeded):
                g.require(1.0, "future")
            self.assertTrue((pathlib.Path(td) / "timing.json").exists())

    def test_dsh_eval_parses_live_generated_section(self):
        import sys
        guard_dir = str(pathlib.Path(__file__).resolve().parent)
        if guard_dir not in sys.path:
            sys.path.insert(0, guard_dir)
        from dsh_eval import _watchdog_reason, parse_active_generated

        sketches = "Hmm. " * 8 + "```\n<a>\n```\n" * 3
        filler = "".join(f"plan line {i:04d} coordinate detail\n" for i in range(1100))
        healthy_think = (sketches + filler)[:32677]
        sample = (
            "===== request 1 t0 s0 =====\n"
            "--- generated text ---\n"
            "```a```\n```b```\n"
            "reasoning:\nfinished\n"
            "===== end request 1 =====\n"
            "===== request 2 t1 s1 =====\n"
            "--- generated text ---\n\n"
            "--- trace: prefill done; decode_max=16384 ---\n\n"
            + healthy_think + "\n"
            "===== request 3 t2 s2 =====\n"
            "--- generated text ---\n"
            "--- trace: prefill done; decode_max=16384 ---\n"
            "done thinking\n</think>\n"
            '<｜DSML｜ invoke name="write">```html\n<html></html>\n```\n'
        )
        rows = {r["req"]: r for r in parse_active_generated(sample, 1)}
        self.assertEqual(set(rows), {2, 3})
        self.assertTrue(rows[2]["in_think"])
        self.assertEqual(rows[2]["fences"], 6)
        self.assertLess(rows[2]["fenced_chars"], 600)
        self.assertIsNone(_watchdog_reason([rows[2]], "generating", 276.0, 9131, 279.0, 1800, 600, 20000, 900))
        self.assertFalse(rows[3]["in_think"])
        self.assertEqual(rows[3]["fences"], 0)
        self.assertIsNone(_watchdog_reason([rows[3]], "generating", 700.0, 22000, 710.0, 1800, 600, 20000, 900))

        official_path_drafts = "===== request 7 t2b s2b =====\n--- generated text ---\n" + "".join(
            f"```path{i}\nM {i} 10 C {i+5} 20 {i+10} 30 {i+15} 40 Z\n```\n" for i in range(24)
        )
        draft_rows = parse_active_generated(official_path_drafts, 1)
        self.assertEqual(draft_rows[0]["fences"], 48)
        self.assertLess(draft_rows[0]["fenced_chars"], 5000)
        self.assertIsNone(_watchdog_reason(draft_rows, "generating", 150.0, 5000, 155.0, 1800, 600, 20000, 900))

        unclosed_trace = (
            "===== request 4 t3 s3 =====\n"
            "--- generated text ---\nplan\n```html\n"
            + "".join(f"<div>row {i:04d} element payload</div>\n" for i in range(450))
        )
        unclosed_rows = parse_active_generated(unclosed_trace, 1)
        self.assertGreaterEqual(unclosed_rows[0]["fenced_chars"], 12000)
        self.assertIn("req_4_fenced_chars=", _watchdog_reason(unclosed_rows, "generating", 120.0, 4000, 125.0, 1800, 600, 20000, 900))

        fence_spiral = "===== request 5 t4 s4 =====\n--- generated text ---\n" + "".join(
            f"```k{i}\nx{i}\n```\n" for i in range(40)
        )
        fence_rows = parse_active_generated(fence_spiral, 1)
        self.assertEqual(_watchdog_reason(fence_rows, "generating", 100.0, 3000, 105.0, 1800, 600, 20000, 900), "req_5_fences_in_think=80")

        hmm_spiral = "===== request 6 t5 s5 =====\n--- generated text ---\n" + "".join(
            f"Hmm step {i}. " for i in range(56)
        )
        hmm_rows = parse_active_generated(hmm_spiral, 1)
        self.assertEqual(_watchdog_reason(hmm_rows, "generating", 100.0, 3000, 105.0, 1800, 600, 20000, 900), "req_6_hmm_spiral=56")

    def test_visual_diag_probe_parsers(self):
        import sys
        guard_dir = str(pathlib.Path(__file__).resolve().parent)
        if guard_dir not in sys.path:
            sys.path.insert(0, guard_dir)
        from visual_diag_probe import parse_tokprobe_line, summarize_adj_rows

        self.assertIsNone(parse_tokprobe_line("锚 ref.bin: S=1536; 真值==23331 的位置 0 处; 其余位置(抽样 10)上 p(23331) 均值 1.00e-05"))
        parsed = parse_tokprobe_line("  位置 10 p(tok)=0.88\n  几何均值 p(tok) = 0.6573; 中位 0.9803; tok 是 argmax 的位置 13/15")
        self.assertEqual(parsed, {"gmean": 0.6573, "argmax_hits": 13, "hits": 15})
        agg = summarize_adj_rows([
            {"seq": "peld_00", "token": "喉", "hits": 1, "ratio": 0.012},
            {"seq": "know_en", "token": "large", "hits": 6, "ratio": 0.451},
            {"seq": "know_zh", "token": "喉", "hits": 15, "ratio": 0.596},
            {"seq": "empty", "token": "长", "hits": 0, "ratio": 0.0},
        ])
        self.assertAlmostEqual(agg["adj_ratio_mean"], round((0.012 + 0.451 + 0.596) / 3, 6))
        self.assertEqual(agg["peld_00_hou"], 0.012)
        self.assertEqual(agg["know_en_large"], 0.451)
        self.assertEqual(agg["know_zh_hou"], 0.596)

    def test_r232_regressions_blocked(self):
        multi_turn_prefix = (
            "<｜System｜>sys<｜User｜>Create an engine animation"
            "<｜Assistant｜><think>Inspect env first.</think>"
            '<｜DSML｜ calls><｜DSML｜ invoke name="bash"></｜DSML｜ invoke></｜DSML｜ calls>'
            "<｜User｜>ok<｜Assistant｜><think>"
        )
        turn1_prefix = "<｜System｜>sys<｜User｜>Create an engine animation<｜Assistant｜><think>"
        write_call = '</think><｜DSML｜ calls><｜DSML｜ invoke name="write"></｜DSML｜ invoke></｜DSML｜ calls><｜end▁of▁sentence｜>'

        # 1. Synthetic Turn-1 dsh write rejected
        t1_write = {"prefix": turn1_prefix, "text": self.good_th + " Now write." + write_call, "eos": False}
        with self.assertRaisesRegex(AssertionError, "Turn-1 dsh write"):
            cg.validate_row(t1_write, 0, self.ban_cjk, self.asc_re)

        # 2. Mid-thought truncated dsh <think> tails rejected; valid multi-turn write passes
        bad_tails = (
            "elbow position = base + a*u + h*perp (choose sign so elbow points outward/down).",
            "- Head group with >=16 primitives, blinking.",
            "scheduler retry_delay=0; run() -> dict results; stats.",
        )
        for idx, tail in enumerate(bad_tails):
            bad_row = {
                "prefix": multi_turn_prefix,
                "text": "Planning coordinate invariants and geometry.\n" + tail + write_call,
                "eos": False,
            }
            with self.assertRaisesRegex(AssertionError, "action-transition closure cue"):
                cg.validate_row(bad_row, idx, self.ban_cjk, self.asc_re)

        good_multi = {
            "prefix": multi_turn_prefix,
            "text": "Verified tmp symlink is ok. Use relative. Let's write." + write_call,
            "eos": False,
        }
        cg.validate_row(good_multi, 0, self.ban_cjk, self.asc_re)

        # 3. Manifest with new_chunks > retention_chunks rejected
        good_cfg = (
            "data=run/data/train.jsonl\neval=run/data/eval.jsonl\nout=run/out\n"
            "init=/golden_r219/ckpt_f32\nvq_init=/golden_r219/ckpt_f32\n"
            "layers=0-39\nrank=128\ntopk=20\nmaxlen=1024\nexpand=0\nprobe_n=0\n"
            "lr=1.5e-5\nbudget_s=120\ndec_boost=5.0\n"
        )
        with tempfile.TemporaryDirectory() as td:
            rd = pathlib.Path(td)
            (rd / "data").mkdir()
            (rd / "data/train.jsonl").write_text(json.dumps(self.good_row) + "\n" + json.dumps(self.good_row) + "\n")
            (rd / "data/eval.jsonl").write_text(json.dumps(self.good_row) + "\n")
            (rd / "data/train.cfg").write_text(good_cfg)
            (rd / "data/manifest.json").write_text(json.dumps({
                "golden_dir": "/golden_r219",
                "new_indices": [0],
                "retention_indices": [1],
                "new_chunks": 31,
                "retention_chunks": 26,
            }))
            with self.assertRaisesRegex(AssertionError, "Chunk share guard"):
                cg.validate_run(rd, "/golden_r219")

            # 4. PTF soft-target validator
            def _write_test_ptf(path: pathlib.Path, soft: bool):
                k, length = 20, 30
                seq = [100 + i for i in range(length)]
                seq[15] = cg.ID_THINK_END
                tid = [i % 10 for i in range((length - 1) * k)]
                tp = [0.0] * ((length - 1) * k)
                rst = [0.0] * (length - 1)
                for row_i in range(length - 1):
                    if soft:
                        tp[row_i * k] = 0.8
                        tp[row_i * k + 1] = 0.15
                        rst[row_i] = 0.05
                    else:
                        tp[row_i * k] = 1.0
                with path.open("wb") as pf:
                    pf.write(struct.pack("<III", 0x31465450, k, 1))
                    pf.write(struct.pack("<I", length))
                    array.array("i", seq).tofile(pf)
                    array.array("i", tid).tofile(pf)
                    array.array("f", tp).tofile(pf)
                    array.array("f", rst).tofile(pf)

            ptf_ok = rd / "ok.ptf"
            _write_test_ptf(ptf_ok, soft=True)
            stats = cg.validate_ptf(ptf_ok, min_records=1)
            self.assertEqual(stats, {"ptf_records": 1, "ptf_min_soft": 29})

            ptf_bad = rd / "onehot.ptf"
            _write_test_ptf(ptf_bad, soft=False)
            with self.assertRaisesRegex(AssertionError, "too few soft teacher targets"):
                cg.validate_ptf(ptf_bad, min_records=1)

        # 5. parse_train_step_losses + check_gate1 reject r232 while accepting r228
        r232_steps = parse_train_step_losses(
            "step 1 ep 1 loss 0.78602 gnorm 0.5\nstep 9 ep 1 loss 0.91745 gnorm 0.6\nstep 30 ep 1 loss 0.14338\n"
        )
        self.assertAlmostEqual(r232_steps["max_step_loss"], 0.91745)
        ok_232, fails_232 = check_gate1(
            {"train_kl_e0": 0.2035, "train_kl_e1": 0.1984, "eval_kl_e0": 0.1849, "eval_kl_e1": 0.1853, "dec_kl_e0": 0.0227, "dec_kl_e1": 0.0230},
            max_step_loss=r232_steps["max_step_loss"],
            max_init_train_kl=0.17,
        )
        self.assertFalse(ok_232)
        self.assertTrue(any("step loss explosion" in f for f in fails_232))
        self.assertTrue(any("step-0 train_kl too high" in f for f in fails_232))

        r228_steps = parse_train_step_losses("step 1 ep 1 loss 0.13244\nstep 10 ep 1 loss 0.10365\n")
        ok_228, fails_228 = check_gate1(
            {"train_kl_e0": 0.1006, "train_kl_e1": 0.0959, "eval_kl_e0": 0.1849, "eval_kl_e1": 0.1836, "dec_kl_e0": 0.0227, "dec_kl_e1": 0.0271},
            max_step_loss=r228_steps["max_step_loss"],
            max_init_train_kl=0.17,
        )
        self.assertTrue(ok_228, fails_228)

        # 6. check_gate2 rejects pf_post_fn drop (0.9372 vs 0.9587) while accepting 0.9568
        g2_base = {
            "code_judge_smin": 0.8495, "official_pel1_smin": 0.9326, "coord_smin": 0.7926,
            "pel_fence": 0.01, "pel_simpl": 0.8933, "pel_te": 0.0, "pf_code_close": 0.4509, "pf_post_fn": 0.9587,
        }
        ok_pfb, fails_pfb = check_gate2(dict(g2_base, bytes=447000000, exit_ctrl=False, pf_post_fn=0.9372), g2_base)
        self.assertFalse(ok_pfb)
        self.assertTrue(any("pf_post_fn=" in f for f in fails_pfb))
        ok_pfg, fails_pfg = check_gate2(dict(g2_base, bytes=447000000, exit_ctrl=False, pf_post_fn=0.9568), g2_base)
        self.assertTrue(ok_pfg, fails_pfg)

    def test_head_only_guard(self):
        ho_row = {"prefix": self.good_row["prefix"], "text": self.good_th, "eos": False, "head_only": True}
        cg.validate_row(ho_row, 0, self.ban_cjk, self.asc_re, is_head_only=True)

        with self.assertRaisesRegex(AssertionError, "must NOT contain </think>"):
            cg.validate_row(dict(ho_row, text=self.good_th + "</think>"), 1, self.ban_cjk, self.asc_re, is_head_only=True)
        with self.assertRaisesRegex(AssertionError, "must set eos=False"):
            cg.validate_row(dict(ho_row, eos=True), 2, self.ban_cjk, self.asc_re, is_head_only=True)
        with self.assertRaisesRegex(AssertionError, "must NOT contain tool calls"):
            cg.validate_row(
                dict(ho_row, text=self.good_th + ' <｜DSML｜ invoke name="write">'),
                3, self.ban_cjk, self.asc_re, is_head_only=True,
            )

        good_cfg = (
            "data=run/data/train.jsonl\neval=run/data/eval.jsonl\nout=run/out\n"
            "init=/golden_r219/ckpt_f32\nvq_init=/golden_r219/ckpt_f32\n"
            "layers=0-39\nrank=128\ntopk=20\nmaxlen=1024\nexpand=0\nprobe_n=0\n"
            "lr=1.5e-5\nbudget_s=120\ndec_boost=5.0\n"
        )
        with tempfile.TemporaryDirectory() as td:
            rd = pathlib.Path(td)
            (rd / "data").mkdir()
            (rd / "data/train.jsonl").write_text(json.dumps(ho_row) + "\n" + json.dumps(self.good_row) + "\n")
            (rd / "data/eval.jsonl").write_text(json.dumps(self.good_row) + "\n")
            (rd / "data/train.cfg").write_text(good_cfg)
            (rd / "data/manifest.json").write_text(json.dumps({
                "golden_dir": "/golden_r219",
                "new_indices": [0],
                "retention_indices": [1],
                "head_only_indices": [0, 1],
            }))
            with self.assertRaisesRegex(AssertionError, "subset of new_indices"):
                cg.validate_run(rd, "/golden_r219")

            def _write_ho_ptf(path: pathlib.Path, with_te: bool, length: int = 30, te_pos: int = 15):
                k = 20
                seq = [100 + i for i in range(length)]
                if with_te:
                    seq[te_pos] = cg.ID_THINK_END
                tid = [i % 10 for i in range((length - 1) * k)]
                tp = [0.0] * ((length - 1) * k)
                rst = [0.05] * (length - 1)
                for row_i in range(length - 1):
                    tp[row_i * k] = 0.8
                    tp[row_i * k + 1] = 0.15
                with path.open("wb") as pf:
                    pf.write(struct.pack("<III", 0x31465450, k, 1))
                    pf.write(struct.pack("<I", length))
                    array.array("i", seq).tofile(pf)
                    array.array("i", tid).tofile(pf)
                    array.array("f", tp).tofile(pf)
                    array.array("f", rst).tofile(pf)

            p_no_te = rd / "ho_ok.ptf"
            _write_ho_ptf(p_no_te, with_te=False)
            stats = cg.validate_ptf(p_no_te, min_records=1, head_only_indices={0})
            self.assertEqual(stats, {"ptf_records": 1, "ptf_min_soft": 29})

            p_prior_te = rd / "ho_prior_ok.ptf"
            _write_ho_ptf(p_prior_te, with_te=True, length=120, te_pos=5)
            stats2 = cg.validate_ptf(p_prior_te, min_records=1, head_only_indices={0})
            self.assertEqual(stats2, {"ptf_records": 1, "ptf_min_soft": 119})

            p_with_te = rd / "ho_bad.ptf"
            _write_ho_ptf(p_with_te, with_te=True)
            with self.assertRaisesRegex(AssertionError, "must not contain ID_THINK_END"):
                cg.validate_ptf(p_with_te, min_records=1, head_only_indices={0})

    def test_stop_gpu_procs_sigkill_and_restore_guards(self):
        from unittest import mock
        import train_and_gate as tg

        pkills = []
        alive_checks = [0]

        def fake_run(cmd, **kwargs):
            if cmd[0] == "pkill":
                pkills.append(tuple(cmd))
                return mock.Mock(returncode=0, stdout="", stderr="")
            if cmd[0] == "pgrep":
                alive_checks[0] += 1
                sigkill_sent = any("-9" in c for c in pkills)
                if sigkill_sent:
                    return mock.Mock(returncode=1, stdout="", stderr="")
                return mock.Mock(returncode=0 if cmd[2] == "ds4-server" else 1, stdout="", stderr="")
            return mock.Mock(returncode=1, stdout="", stderr="")

        t_vals = [0.0]

        def fake_monotonic():
            t_vals[0] += 6.0
            return t_vals[0]

        with mock.patch.object(tg.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(tg.time, "monotonic", side_effect=fake_monotonic), \
             mock.patch.object(tg.time, "sleep"):
            tg._stop_gpu_procs()
        self.assertTrue(any("-9" in c and "ds4-server" in c for c in pkills), pkills)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cand = root / "cand_fp4"
            cand.mkdir()
            with mock.patch.object(tg, "ROOT", root), \
                 mock.patch.object(tg, "_stop_gpu_procs"), \
                 mock.patch.object(tg, "_linux_mem_available_mb", return_value=50000), \
                 mock.patch.object(tg, "_top_rss_summary", return_value="PID RSS"):
                with self.assertRaisesRegex(RuntimeError, "MemAvailable 50000 MB < 100000 MB"):
                    tg.restore_8001(cand)

            fake_proc = mock.Mock()
            fake_proc.poll.return_value = 139

            class _FakePopen:
                def __call__(self, *args, **kwargs):
                    (root / "server_8001.log").write_text("line1\nCUDA crash\n", encoding="utf-8")
                    return fake_proc

            with mock.patch.object(tg, "ROOT", root), \
                 mock.patch.object(tg, "_stop_gpu_procs"), \
                 mock.patch.object(tg, "_linux_mem_available_mb", return_value=112000), \
                 mock.patch.object(tg.subprocess, "Popen", new=_FakePopen()):
                with self.assertRaisesRegex(RuntimeError, "exited early with rc=139"):
                    tg.restore_8001(cand)


if __name__ == "__main__":
    unittest.main(verbosity=2)
