"""Persistent SQLite tuning cache.

The cache key is deliberately structural:
``(graph_signature, shape_key, dtype, layout, spec_name, exec_backend,
inductortune_version)``. Changing any of these invalidates the entry: a new
shape, a new placement, a different accelerator spec or a different execution
path never reuses a stale winner.

Location: ``~/.cache/inductortune/tuning.db`` (override with
``INDUCTORTUNE_CACHE``). ``INDUCTORTUNE_CACHE=:memory:`` is supported for tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["TuningCache", "CacheEntry", "default_cache_path"]


def default_cache_path() -> Path:
    override = os.environ.get("INDUCTORTUNE_CACHE")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "inductortune" / "tuning.db"


@dataclass
class CacheEntry:
    key: str
    graph_signature: str
    shape_key: str
    dtype: str
    layout: str
    spec_name: str
    exec_backend: str
    version: str
    payload: dict[str, Any]
    tuning_time_s: float
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "graph_signature": self.graph_signature,
            "shape_key": self.shape_key,
            "dtype": self.dtype,
            "layout": self.layout,
            "spec_name": self.spec_name,
            "exec_backend": self.exec_backend,
            "version": self.version,
            "payload": self.payload,
            "tuning_time_s": self.tuning_time_s,
            "created_at": self.created_at,
        }


class TuningCache:
    """Thin, versioned SQLite cache with a JSON export path."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_cache_path()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tuning_cache (
                key TEXT PRIMARY KEY,
                graph_signature TEXT NOT NULL,
                shape_key TEXT NOT NULL,
                dtype TEXT NOT NULL,
                layout TEXT NOT NULL,
                spec_name TEXT NOT NULL,
                exec_backend TEXT NOT NULL,
                version TEXT NOT NULL,
                payload TEXT NOT NULL,
                tuning_time_s REAL NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------ keys
    @staticmethod
    def make_key(
        graph_signature: str,
        shape_key: str,
        dtype: str,
        layout: str,
        spec_name: str,
        exec_backend: str,
        version: str,
    ) -> str:
        blob = "|".join(
            [graph_signature, shape_key, dtype, layout, spec_name, exec_backend, version]
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    # ------------------------------------------------------------------- API
    def get(
        self,
        graph_signature: str,
        shape_key: str,
        dtype: str,
        layout: str,
        spec_name: str,
        exec_backend: str,
        version: str,
    ) -> CacheEntry | None:
        key = self.make_key(
            graph_signature, shape_key, dtype, layout, spec_name, exec_backend, version
        )
        row = self._conn.execute(
            "SELECT key, graph_signature, shape_key, dtype, layout, spec_name, exec_backend, "
            "version, payload, tuning_time_s, created_at FROM tuning_cache WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return CacheEntry(
            key=row[0],
            graph_signature=row[1],
            shape_key=row[2],
            dtype=row[3],
            layout=row[4],
            spec_name=row[5],
            exec_backend=row[6],
            version=row[7],
            payload=json.loads(row[8]),
            tuning_time_s=float(row[9]),
            created_at=float(row[10]),
        )

    def put(
        self,
        graph_signature: str,
        shape_key: str,
        dtype: str,
        layout: str,
        spec_name: str,
        exec_backend: str,
        version: str,
        payload: dict[str, Any],
        tuning_time_s: float,
    ) -> CacheEntry:
        key = self.make_key(
            graph_signature, shape_key, dtype, layout, spec_name, exec_backend, version
        )
        now = time.time()
        self._conn.execute(
            "INSERT OR REPLACE INTO tuning_cache VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                graph_signature,
                shape_key,
                dtype,
                layout,
                spec_name,
                exec_backend,
                version,
                json.dumps(payload, sort_keys=True),
                float(tuning_time_s),
                now,
            ),
        )
        self._conn.commit()
        return CacheEntry(
            key=key,
            graph_signature=graph_signature,
            shape_key=shape_key,
            dtype=dtype,
            layout=layout,
            spec_name=spec_name,
            exec_backend=exec_backend,
            version=version,
            payload=payload,
            tuning_time_s=tuning_time_s,
            created_at=now,
        )

    def stats(self) -> dict[str, Any]:
        count = self._conn.execute("SELECT COUNT(*) FROM tuning_cache").fetchone()[0]
        total = self._conn.execute("SELECT COALESCE(SUM(tuning_time_s), 0) FROM tuning_cache").fetchone()[0]
        newest = self._conn.execute("SELECT MAX(created_at) FROM tuning_cache").fetchone()[0]
        return {
            "path": str(self.path).replace(str(Path.home()), "~"),
            "entries": int(count),
            "total_tuning_seconds": float(total),
            "newest_entry_unix": float(newest) if newest else None,
        }

    def export_json(self, path: str | Path) -> Path:
        rows = self._conn.execute(
            "SELECT key, graph_signature, shape_key, dtype, layout, spec_name, exec_backend, "
            "version, payload, tuning_time_s, created_at FROM tuning_cache ORDER BY created_at"
        ).fetchall()
        entries = [
            {
                "key": r[0],
                "graph_signature": r[1],
                "shape_key": r[2],
                "dtype": r[3],
                "layout": r[4],
                "spec_name": r[5],
                "exec_backend": r[6],
                "version": r[7],
                "payload": json.loads(r[8]),
                "tuning_time_s": r[9],
                "created_at": r[10],
            }
            for r in rows
        ]
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
        return out

    def clear(self) -> int:
        count = self._conn.execute("SELECT COUNT(*) FROM tuning_cache").fetchone()[0]
        self._conn.execute("DELETE FROM tuning_cache")
        self._conn.commit()
        return int(count)

    def close(self) -> None:
        self._conn.close()

    def __len__(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM tuning_cache").fetchone()[0])
