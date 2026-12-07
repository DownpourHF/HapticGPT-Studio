"""Versioned, bounded SQLite cache with integrity-checked byte payloads."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sqlite3
from threading import RLock
import time


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def identity(value):
    return sha256(encoded(value)).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class Cache:
    namespaces = frozenset({"generation", "features", "reward", "analysis"})

    def __init__(self, path, max_bytes=128 * 1024**2):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("cache max_bytes must be positive")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.capacity = max_bytes
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS phase9a_cache_v1(
            namespace TEXT, key TEXT, metadata BLOB, raw BLOB, canonical BLOB, checksum TEXT,
            bytes INTEGER, touched REAL, PRIMARY KEY(namespace,key))""")

    def get(self, namespace, key):
        with self.lock, self.db:
            row = self.db.execute(
                "SELECT metadata, raw, canonical, checksum FROM phase9a_cache_v1 WHERE namespace=? AND key=?",
                (namespace, key)).fetchone()
            if row is None:
                return None, "miss"
            metadata, raw, canonical, checksum = row
            hashed = identity([namespace, key, *(sha256(blob).hexdigest() for blob in (metadata, raw, canonical))])
            if hashed != checksum:
                self.invalidate(namespace, key)
                return None, "invalidated_corrupt"
            self.db.execute("UPDATE phase9a_cache_v1 SET touched=? WHERE namespace=? AND key=?",
                            (time.time(), namespace, key))
            return (json.loads(metadata), raw, canonical), "hit"

    def put(self, namespace, key, metadata, raw=b"", canonical=b""):
        if namespace not in self.namespaces:
            raise ValueError("unknown cache namespace")
        meta = encoded(metadata)
        size = len(meta) + len(raw) + len(canonical)
        if size > self.capacity:
            return False
        checksum = identity([namespace, key, *(sha256(blob).hexdigest() for blob in (meta, raw, canonical))])
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO phase9a_cache_v1 VALUES (?,?,?,?,?,?,?,?)",
                            (namespace, key, meta, raw, canonical, checksum, size, time.time()))
            total = self.db.execute("SELECT SUM(bytes) FROM phase9a_cache_v1").fetchone()[0]
            while total > self.capacity:
                scope, oldest, size = self.db.execute(
                    "SELECT namespace,key,bytes FROM phase9a_cache_v1 ORDER BY touched LIMIT 1").fetchone()
                self.db.execute("DELETE FROM phase9a_cache_v1 WHERE namespace=? AND key=?", (scope, oldest))
                total -= size
        return True

    def invalidate(self, namespace, key=None):
        with self.lock, self.db:
            if key is None:
                return self.db.execute("DELETE FROM phase9a_cache_v1 WHERE namespace=?", (namespace,)).rowcount
            return self.db.execute("DELETE FROM phase9a_cache_v1 WHERE namespace=? AND key=?", (namespace, key)).rowcount

    def inventory(self):
        with self.lock:
            rows = self.db.execute("SELECT namespace,COUNT(*),SUM(bytes) FROM phase9a_cache_v1 GROUP BY namespace")
            return {namespace: {"entries": count, "payload_bytes": size} for namespace, count, size in rows}

    def close(self):
        with self.lock:
            self.db.close()
