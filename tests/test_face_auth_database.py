import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from face_auth import database


class TestFaceAuthDatabase(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.db_path = Path(self.temp_dir.name) / "test_users.db"
        self.key_path = Path(self.temp_dir.name) / ".test_biometric.key"

        self.db_patch = patch.object(
            database, "DATABASE_PATH", self.db_path
        )
        self.key_patch = patch.object(
            database, "KEY_PATH", self.key_path
        )

        self.db_patch.start()
        self.key_patch.start()

        database.initialize_database()

        self.embedding = [0.1] * 128

    def tearDown(self):
        self.key_patch.stop()
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_password_hashing(self):
        salt, password_hash = database.hash_password("TestPass123")

        self.assertTrue(
            database.verify_password(
                "TestPass123", salt, password_hash
            )
        )

        self.assertFalse(
            database.verify_password(
                "WrongPass123", salt, password_hash
            )
        )

    def test_biometric_encryption(self):
        encrypted = database.encrypt_embedding(self.embedding)

        self.assertNotEqual(encrypted, str(self.embedding))

        decrypted = database.decrypt_embedding(encrypted)

        self.assertEqual(decrypted, self.embedding)

    def test_user_registration(self):
        user_id = database.register_user(
            "Test User",
            "test@example.com",
            "TestPass123",
            self.embedding
        )

        user = database.get_user_by_email("test@example.com")

        self.assertIsNotNone(user)
        self.assertEqual(user["id"], user_id)

        decrypted = database.get_face_embedding(user)

        self.assertEqual(decrypted, self.embedding)

    def test_duplicate_email(self):
        database.register_user(
            "Test User",
            "test@example.com",
            "TestPass123",
            self.embedding
        )

        with self.assertRaises(ValueError):
            database.register_user(
                "Another User",
                "test@example.com",
                "AnotherPass123",
                self.embedding
            )

    def test_login_history(self):
        user_id = database.register_user(
            "Test User",
            "test@example.com",
            "TestPass123",
            self.embedding
        )

        database.record_login(
            user_id,
            "test@example.com",
            "SUCCESS",
            "Test login"
        )

        history = database.get_login_history("test@example.com")

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["status"], "SUCCESS")


if __name__ == "__main__":
    unittest.main()