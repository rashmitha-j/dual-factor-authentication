
import sqlite3
import hashlib
import secrets
import json
from contextlib import contextmanager

from pathlib import Path
from datetime import datetime, timezone
from cryptography.fernet import Fernet, InvalidToken


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_PATH = PROJECT_ROOT / "face_auth" / "users.db"
KEY_PATH = PROJECT_ROOT / "face_auth" / ".biometric.key"


# ---------------- DATABASE CONNECTION ----------------

@contextmanager
def get_connection():
    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=10
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 10000")

    try:
        with connection:
            yield connection
    finally:
        connection.close()
# ---------------- BIOMETRIC ENCRYPTION ----------------

def get_encryption_key():
    if KEY_PATH.exists():
        return KEY_PATH.read_bytes()

    key = Fernet.generate_key()

    KEY_PATH.write_bytes(key)

    print("Biometric encryption key created.")

    return key


def get_cipher():
    return Fernet(get_encryption_key())


def encrypt_embedding(embedding):
    embedding_json = json.dumps(
        [float(value) for value in embedding]
    )

    encrypted_data = get_cipher().encrypt(
        embedding_json.encode("utf-8")
    )

    return encrypted_data.decode("utf-8")


def decrypt_embedding(encrypted_data):
    try:
        decrypted_data = get_cipher().decrypt(
            encrypted_data.encode("utf-8")
        )

        return json.loads(decrypted_data.decode("utf-8"))

    except (InvalidToken, ValueError, TypeError):
        raise ValueError(
            "Could not decrypt biometric data. "
            "Check whether the encryption key is correct."
        )


# ---------------- DATABASE INITIALIZATION ----------------

def initialize_database():
    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                face_embedding TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS login_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                email TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                login_time TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_login_email
            ON login_history(email)
        """)

    print("Database initialized successfully.")


# ---------------- PASSWORD SECURITY ----------------

def hash_password(password, salt=None):

    if not isinstance(password, str) or len(password) < 8:
        raise ValueError(
            "Password must contain at least 8 characters."
        )

    salt = salt or secrets.token_bytes(16)

    password_hash = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=2**14,
        r=8,
        p=1,
        dklen=64
    )

    return salt.hex(), password_hash.hex()


def verify_password(password, salt_hex, stored_hash):

    try:
        salt = bytes.fromhex(salt_hex)

        _, calculated_hash = hash_password(
            password,
            salt
        )

        return secrets.compare_digest(
            calculated_hash,
            stored_hash
        )

    except (ValueError, TypeError):
        return False


# ---------------- USER REGISTRATION ----------------

def register_user(name, email, password, face_embedding):

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Name is required.")

    if not isinstance(email, str) or not email.strip():
        raise ValueError("Email is required.")

    if face_embedding is None:
        raise ValueError("Face embedding is required.")

    embedding = [float(value) for value in face_embedding]

    if len(embedding) != 128:
        raise ValueError("Invalid face embedding dimensions.")

    salt, password_hash = hash_password(password)

    # Encrypt face embedding before database storage
    encrypted_embedding = encrypt_embedding(embedding)

    created_at = datetime.now(timezone.utc).isoformat()

    try:
        with get_connection() as connection:

            cursor = connection.execute("""
                INSERT INTO users (
                    name,
                    email,
                    password_hash,
                    password_salt,
                    face_embedding,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                name.strip(),
                email.strip().lower(),
                password_hash,
                salt,
                encrypted_embedding,
                created_at
            ))

            return cursor.lastrowid

    except sqlite3.IntegrityError:
        raise ValueError(
            "An account with this email already exists."
        )


# ---------------- USER RETRIEVAL ----------------

def get_user_by_email(email):

    with get_connection() as connection:

        return connection.execute("""
            SELECT * FROM users WHERE email = ?
        """, (email.strip().lower(),)).fetchone()


def get_face_embedding(user):

    if user is None:
        return None

    stored_data = user["face_embedding"]

    # Support existing accounts whose embeddings were
    # stored as plain JSON before encryption was added.
    if not stored_data.startswith("gAAAA"):
        try:
            embedding = json.loads(stored_data)

            encrypted_embedding = encrypt_embedding(embedding)

            with get_connection() as connection:
                connection.execute("""
                    UPDATE users
                    SET face_embedding = ?
                    WHERE id = ?
                """, (
                    encrypted_embedding,
                    user["id"]
                ))

            return embedding

        except (json.JSONDecodeError, ValueError, TypeError):
            raise ValueError("Invalid stored face embedding.")

    return decrypt_embedding(stored_data)


# ---------------- LOGIN HISTORY ----------------

def record_login(user_id, email, status, reason=""):

    login_time = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO login_history (
                user_id,
                email,
                status,
                reason,
                login_time
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            email.strip().lower(),
            status,
            reason,
            login_time
        ))


def get_login_history(email):

    with get_connection() as connection:

        return connection.execute("""
            SELECT status, reason, login_time
            FROM login_history
            WHERE email = ?
            ORDER BY id DESC
        """, (email.strip().lower(),)).fetchall()


# ---------------- MAIN ----------------

if __name__ == "__main__":
    initialize_database()
