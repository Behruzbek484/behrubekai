"""
Lossless inferens tezligi (inference_tuning, KV-prefiks saqlash, O(1) sikl tekshiruvi,
tezkor RAM governor va profil xotira keshi) uchun birlik testlari.
"""

import os
import sys
import unittest

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from chat_memory import build_unified_memory_block, extract_structured_session_memory
from inference_tuning import (
    compose_system_prompt_with_profile,
    compute_optimal_cpu_config,
    has_repetition_loop_window,
    should_append_format_cue,
    should_append_math_rule,
)
from system_monitor import get_lightweight_governor_hint


class TestInferenceTuning(unittest.TestCase):
    def test_optimal_cpu_config_4_cores_12gb_ram(self):
        cfg = compute_optimal_cpu_config(total_cpus=4, total_ram_gb=12.0)
        self.assertEqual(cfg["n_threads"], 3)
        self.assertEqual(cfg["n_threads_batch"], 3)
        self.assertEqual(cfg["n_batch"], 512)
        self.assertEqual(cfg["n_ubatch"], 512)
        self.assertTrue(cfg["use_mmap"])
        self.assertTrue(cfg["flash_attn"])
        self.assertEqual(cfg["type_k"], 8)
        self.assertEqual(cfg["type_v"], 8)

    def test_optimal_cpu_config_high_ram_f16_kv(self):
        cfg = compute_optimal_cpu_config(total_cpus=8, total_ram_gb=16.0)
        self.assertEqual(cfg["n_threads"], 7)
        self.assertEqual(cfg["n_threads_batch"], 8)
        self.assertTrue(cfg["use_mmap"])
        self.assertTrue(cfg["flash_attn"])
        self.assertIsNone(cfg["type_k"])
        self.assertIsNone(cfg["type_v"])

    def test_kv_preserving_suffix_guards(self):
        self.assertFalse(
            should_append_math_rule(
                "Salom, 2+2 nechchi? Faqat raqam.",
                is_math_logic_query=True,
                effective_thinking=False,
            )
        )
        self.assertTrue(
            should_append_math_rule(
                "Kitob va daftar birgalikda 45000 so'm turadi, kitob daftardan 15000 so'm qimmat. Har biri qancha?",
                is_math_logic_query=True,
                effective_thinking=False,
            )
        )
        self.assertFalse(should_append_format_cue("python list va tuple farqi nima? qisqacha ayt."))
        self.assertTrue(should_append_format_cue("list va tuple farqini jadval ko'rinishida yoz."))

    def test_system_prompt_with_profile_preserves_kv_prefix_and_avoids_duplication(self):
        sys_text = compose_system_prompt_with_profile(
            "Sen yordamchisan.",
            "<user_profile>\n- Ismi: Murod\n</user_profile>",
        )
        self.assertTrue(sys_text.startswith("Sen yordamchisan."))
        self.assertIn("<user_profile>", sys_text)

        turns = [
            {"role": "user", "content": "mening ismim murod, dear murod deb chaqir"},
            {"role": "assistant", "content": "Salom Dear Murod!"},
        ]
        structured = extract_structured_session_memory(turns)
        mem_block = build_unified_memory_block(
            structured_memory=structured,
            recalled_matches=[],
            has_evicted_turns=False,
            explicit_recall=False,
            user_profile_block="",
            profile_in_system=True,
        )
        self.assertEqual(mem_block, "")

    def test_tail_window_repetition_detector_catches_loops_without_false_positives(self):
        normal_chunks = [f"Qator {i}: noyob va foydali izoh matni bu yerda.\n" for i in range(40)]
        self.assertFalse(has_repetition_loop_window(normal_chunks, in_think_phase=False))

        loop_line = "Bu aynan takrorlanayotgan uzoq jumla bo'lib, siklga tushib qolgan.\n"
        loop_chunks = normal_chunks + [loop_line, loop_line, loop_line, loop_line]
        self.assertTrue(has_repetition_loop_window(loop_chunks, in_think_phase=False))

        think_block = "Men avval bu shartni tekshirib chiqishim kerak, keyin esa natijani qayta hisoblayman va xulosa chiqaraman.\n\n"
        self.assertTrue(
            has_repetition_loop_window(
                [think_block, think_block, think_block],
                in_think_phase=True,
            )
        )

    def test_lightweight_governor_hint_is_fast_and_valid(self):
        hint = get_lightweight_governor_hint(ctx_size=8192)
        self.assertIn(hint["governor_mode"], ("full_performance", "eco_guard"))
        self.assertGreater(hint["total_ram_gb"], 0)

    def test_prewarm_system_prefix_is_preemptible_and_respects_add_bos(self):
        from app import LlamaCppRuntime

        rt = LlamaCppRuntime()
        self.assertGreaterEqual(rt.worker_threads, 2)

        eval_chunks = []
        seen_add_bos = []

        class _FakeModel:
            def add_bos_token(self):
                return False

        class _FakeLLM:
            _model = _FakeModel()

            def tokenize(self, data, add_bos=True, special=True):
                seen_add_bos.append(add_bos)
                return list(range(300))

            def reset(self):
                pass

            def eval(self, toks):
                eval_chunks.append(len(toks))
                # Birinchi 128-token bo'lakdan keyin haqiqiy foydalanuvchi so'rovi prewarm'ni to'xtatadi
                if len(eval_chunks) == 1:
                    req_id, _ = rt.start_session_request("real_user_session")
                    rt.preempt_other_sessions("real_user_session", req_id)

        rt.llm = _FakeLLM()
        ok = rt.prewarm_system_prefix("Sen yordamchisan.")
        self.assertFalse(ok)
        self.assertEqual(seen_add_bos, [False])
        self.assertEqual(eval_chunks, [64])
        self.assertIsNone(rt._holder_sid)


if __name__ == "__main__":
    unittest.main()
