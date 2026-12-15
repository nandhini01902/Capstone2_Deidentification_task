"""Encrypted pseudonym vault.

* Pseudonyms are deterministic: entry_id = HMAC-SHA256(key, scope|type|normalised value),
  so the same entity always gets the same pseudonym, across documents and across runs.
* The mapping (entry_id -> original, pseudonym) is stored encrypted with Fernet
  (AES-128-CBC + HMAC-SHA256). Without DEID_VAULT_KEY the file is useless.
* De-identified documents carry a *manifest* (offsets + entry ids only, no PHI). An
  authorised user with the key can reverse every replacement exactly.
* Every re-identification is written to an audit log (who, when, which document; no PHI).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from filelock import FileLock

ENV_KEY = "DEID_VAULT_KEY"


def generate_key() -> str:
    return Fernet.generate_key().decode()


def _derive(master: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(master)


class AccessDenied(PermissionError):
    pass


class PseudonymVault:
    def __init__(self, path: str | Path, key: str | None = None,
                 authorized_users: list[str] | None = None, audit_log: str | Path | None = None):
        key = key or os.environ.get(ENV_KEY)
        if not key:
            raise ValueError(f"No vault key. Run `deid keygen` and export {ENV_KEY}=<key>.")
        self.path = Path(path)
        self.fernet = Fernet(key.encode() if isinstance(key, str) else key)
        master = base64.urlsafe_b64decode(key)
        self._hmac_key = _derive(master, b"deid-pseudonym-hmac")
        self.authorized_users = set(authorized_users or [])
        self.audit_log = Path(audit_log) if audit_log else self.path.with_suffix(".audit.log")
        self.entries: dict[str, dict] = {}        # entry_id -> {type, scope, original, pseudonym}
        self.token_map: dict[str, str] = {}       # name token -> surrogate token
        self.used: dict[str, set] = {}            # type -> pseudonyms already issued (uniqueness)
        self._persisted = self.path.read_bytes() if self.path.exists() else None
        if self._persisted is not None:
            self._load()

    # ---------------------------------------------------------------- crypto
    def hmac_int(self, *parts: str) -> int:
        msg = "|".join(parts).encode("utf-8")
        return int.from_bytes(hmac.new(self._hmac_key, msg, hashlib.sha256).digest()[:8], "big")

    def entry_id(self, scope: str, typ: str, norm: str) -> str:
        msg = f"{scope}|{typ}|{norm}".encode("utf-8")
        return hmac.new(self._hmac_key, msg, hashlib.sha256).hexdigest()[:24]

    def sign_document(self, text: str, manifest: dict) -> str:
        payload = json.dumps([text, manifest], sort_keys=True, separators=(",", ":")).encode()
        return hmac.new(self._hmac_key, b"deid-document-v1\0" + payload, hashlib.sha256).hexdigest()

    # --------------------------------------------------------------- storage
    def _load(self):
        try:
            blob = self.fernet.decrypt(self._persisted)
        except InvalidToken as exc:
            raise AccessDenied("Vault key is wrong or vault file was tampered with.") from exc
        data = json.loads(blob)
        self.entries = data["entries"]
        self.token_map = data["token_map"]
        self.used = {k: set(v) for k, v in data["used"].items()}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        blob = json.dumps({"entries": self.entries, "token_map": self.token_map,
                           "used": {k: sorted(v) for k, v in self.used.items()}}).encode("utf-8")
        encrypted = self.fernet.encrypt(blob)
        with FileLock(str(self.path) + ".lock", timeout=30):
            current = self.path.read_bytes() if self.path.exists() else None
            if current != self._persisted:
                raise RuntimeError("Vault changed during processing. Reload and retry the batch.")
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
                tmp = Path(f.name)
                try:
                    f.write(encrypted)
                    f.close()
                    os.replace(tmp, self.path)
                finally:
                    f.close()
                    tmp.unlink(missing_ok=True)
            self._persisted = encrypted

    # ---------------------------------------------------------------- access
    def reserve(self, typ: str, candidate: str) -> bool:
        """Claim a pseudonym for a type; returns False if already used by another entity."""
        bucket = self.used.setdefault(typ, set())
        if candidate in bucket:
            return False
        bucket.add(candidate)
        return True

    def authorize(self, user: str, doc_id: str) -> None:
        if user not in self.authorized_users:
            self._audit(user, doc_id, "DENIED")
            raise AccessDenied(f"User '{user}' is not authorised for re-identification.")

    def lookup(self, entry_id: str, user: str, doc_id: str = "") -> dict:
        self.authorize(user, doc_id)
        return self.entries[entry_id]

    def _audit(self, user: str, doc_id: str, outcome: str, n: int = 0):
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "user": user,
                                "doc_id": doc_id, "outcome": outcome, "replacements": n}) + "\n")
