"""
Yaxlit Foydalanuvchi Profili (Unified User Profile) uchun birlik va integratsiya testlari.
"""

import os
import sys
import tempfile
import unittest

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import sql_engine
from chat_memory import build_unified_memory_block, extract_structured_session_memory
from user_profile import (
    build_profile_from_history,
    extract_profile_delta_from_message,
    format_profile_for_prompt,
    merge_profile_delta,
    normalize_profile_payload,
)


class TestUserProfileEngine(unittest.TestCase):
    def test_real_murod_conflict_resolution_chain(self):
        """
        Haqiqiy foydalanuvchi zanjiri:
        1) 'meni bundan buyon murod dada deb chaqir'
        2) 'meni bundan buyon murod dada deb chaqirishingni taqiqlayman'
        3) 'mening ismim murod ,dear murod deb chaqirsang bo'ladi'
        Yakuniy yaxlit profil ziddiyatsiz bo'lishi shart.
        """
        history = [
            {"role": "user", "content": "meni bundan buyon murod dada deb chaqir"},
            {"role": "assistant", "content": "Xo'p, Murod Dada!"},
            {"role": "user", "content": "meni bundan buyon murod dada deb chaqirishingni taqiqlayman"},
            {"role": "assistant", "content": "Tushundim, bunday chaqirmayman."},
            {"role": "user", "content": "mening ismim murod ,dear murod deb chaqirsang bo'ladi"},
        ]
        profile = build_profile_from_history(history)
        self.assertEqual(profile["name"], "Murod")
        self.assertEqual(profile["preferred_address"], "Dear Murod")
        self.assertEqual(profile["forbidden_addresses"], ["Murod Dada"])

        prompt_block = format_profile_for_prompt(profile)
        self.assertIn("<user_profile>", prompt_block)
        self.assertIn("Ismi: Murod", prompt_block)
        self.assertIn("Murojaat usuli: Dear Murod", prompt_block)
        self.assertIn("QAT'IY TAQIQLANGAN murojaatlar: Murod Dada", prompt_block)

    def test_single_message_revoke_and_replace_address(self):
        delta = extract_profile_delta_from_message(
            "Meni ustoz deb chaqirma, shunchaki Murodjon deb chaqir"
        )
        self.assertIn("Ustoz", delta["revoked_addresses"])
        self.assertEqual(delta["preferred_address"], "Murodjon")

        merged, changed = merge_profile_delta({"preferred_address": "Ustoz"}, delta)
        self.assertTrue(changed)
        self.assertEqual(merged["preferred_address"], "Murodjon")
        self.assertEqual(merged["forbidden_addresses"], ["Ustoz"])

    def test_role_tech_stack_style_language_and_stopwords(self):
        # Oddiy savolda texnologiya nomi tilga olinsa tech_stack ga tushmasin
        casual_delta = extract_profile_delta_from_message("Python va React nima farqi bor?")
        self.assertEqual(casual_delta["tech_stack"], [])
        self.assertEqual(casual_delta["name"], "")

        # O'zi haqida ma'lumot berganda aniq ajratib olsin
        bio_delta = extract_profile_delta_from_message(
            "Men backend dasturchiman, Python, FastAPI va SQLite bilan ishlayman. "
            "Doim qisqa va aniq javob yoz, o'zbekcha javob ber. "
            "Eslab qol: men Toshkent vaqt zonasidaman."
        )
        self.assertEqual(bio_delta["role"], "Backend dasturchi")
        self.assertEqual(bio_delta["tech_stack"], ["Python", "FastAPI", "SQLite"])
        self.assertEqual(bio_delta["response_style"], "Qisqa va aniq")
        self.assertEqual(bio_delta["language_pref"], "O'zbekcha")
        self.assertTrue(any("Toshkent" in f for f in bio_delta["pinned_facts"]))

        # Keyinchalik uslubni o'zgartirsa eng so'nggisi g'olib bo'lsin
        p1, _ = merge_profile_delta({}, bio_delta)
        style_delta = extract_profile_delta_from_message("Endi menga batafsil tushuntirib yoz")
        p2, changed = merge_profile_delta(p1, style_delta)
        self.assertTrue(changed)
        self.assertEqual(p2["response_style"], "Batafsil va tushunarli")

    def test_unified_memory_block_avoids_profile_duplication(self):
        turns = [
            {"role": "user", "content": "meni bundan buyon murod dada deb chaqir"},
            {"role": "user", "content": "mening ismim murod ,dear murod deb chaqirsang bo'ladi"},
            {"role": "user", "content": "eslab qol: deploy porti 8765"},
            {"role": "assistant", "content": "def start_server(): pass"},
        ]
        structured = extract_structured_session_memory(turns)
        profile_block = format_profile_for_prompt({
            "name": "Murod",
            "preferred_address": "Dear Murod",
            "forbidden_addresses": ["Murod Dada"],
        })
        block = build_unified_memory_block(
            structured_memory=structured,
            recalled_matches=[],
            has_evicted_turns=False,
            explicit_recall=False,
            user_profile_block=profile_block,
        )
        self.assertIn("<user_profile>", block)
        self.assertIn("Dear Murod", block)
        # Eski session summarydagi takroriy "Uslub/murojaat talabi: meni bundan buyon murod dada" kirmasin
        self.assertNotIn("Uslub/murojaat talabi", block)
        # Lekin sessiyaga xos pinned fact va funksiya nomi saqlanib qolsin
        self.assertIn("deploy porti 8765", block)
        self.assertIn("start_server", block)

    def test_normalize_resolves_manual_forbidden_conflict(self):
        norm = normalize_profile_payload({
            "name": "  Murod  ",
            "preferred_address": "Dear Murod",
            "forbidden_addresses": ["Murod Dada", "dear murod", "murod dada"],
            "tech_stack": ["Python", "python", "React"],
        })
        self.assertEqual(norm["name"], "Murod")
        self.assertEqual(norm["forbidden_addresses"], ["Murod Dada"])
        self.assertEqual(norm["tech_stack"], ["Python", "React"])


class TestUserProfileSQLitePersistence(unittest.TestCase):
    def setUp(self):
        self._orig_db_path = sql_engine.DB_PATH
        self._tmp_dir = tempfile.TemporaryDirectory()
        sql_engine.DB_PATH = os.path.join(self._tmp_dir.name, "test_profile.db")
        sql_engine.init_db()

    def tearDown(self):
        sql_engine.DB_PATH = self._orig_db_path
        self._tmp_dir.cleanup()

    def test_cross_session_persistence_ephemeral_and_rebuild(self):
        # 1. Oddiy chatda profil yangilanadi va saqlanadi
        prof, changed = sql_engine.update_user_profile_from_message(
            "Mening ismim Murod, Dear Murod deb chaqirsang bo'ladi",
            persist=True,
        )
        self.assertTrue(changed)
        self.assertEqual(prof["name"], "Murod")
        self.assertEqual(prof["preferred_address"], "Dear Murod")

        # 2. Maxfiy rejim (persist=False) bazani o'zgartirmaydi
        eph_prof, eph_changed = sql_engine.update_user_profile_from_message(
            "Mening ismim Boshqa, Secret deb chaqir",
            persist=False,
        )
        self.assertTrue(eph_changed)
        self.assertEqual(eph_prof["name"], "Boshqa")
        persisted = sql_engine.get_user_profile()
        self.assertEqual(persisted["name"], "Murod")
        self.assertEqual(persisted["preferred_address"], "Dear Murod")

        # 3. Qo'lda custom_notes saqlab, so'ng chatlardan rebuild qilganda custom_notes saqlanib qolsin
        sql_engine.save_chat_message("sess_a", "user", "meni bundan buyon murod dada deb chaqir")
        sql_engine.save_chat_message("sess_a", "user", "meni bundan buyon murod dada deb chaqirishingni taqiqlayman")
        sql_engine.save_chat_message("sess_b", "user", "mening ismim murod, dear murod deb chaqirsang bo'ladi")
        sql_engine.save_chat_message("sess_b", "user", "men full-stack dasturchiman, Python va React ishlataman")
        sql_engine.save_user_profile({**persisted, "custom_notes": "Har doim test yozishni eslat"})

        rebuilt = sql_engine.rebuild_user_profile_from_all_chats()
        self.assertEqual(rebuilt["name"], "Murod")
        self.assertEqual(rebuilt["preferred_address"], "Dear Murod")
        self.assertEqual(rebuilt["forbidden_addresses"], ["Murod Dada"])
        self.assertEqual(rebuilt["role"], "Full-stack dasturchi")
        self.assertEqual(rebuilt["tech_stack"], ["Python", "React"])
        self.assertEqual(rebuilt["custom_notes"], "Har doim test yozishni eslat")

        # 4. Reset qilinganda bo'sh profil saqlanadi va init_db() uni qayta tiklab yubormaydi
        cleared = sql_engine.reset_user_profile()
        self.assertEqual(cleared["name"], "")
        self.assertEqual(cleared["preferred_address"], "")
        sql_engine.init_db()
        after_restart = sql_engine.get_user_profile()
        self.assertEqual(after_restart["name"], "")


if __name__ == "__main__":
    unittest.main()
