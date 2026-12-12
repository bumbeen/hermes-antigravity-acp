"""Unit tests for session_store.py (SQLite persistence, perms, pruning, and transcript fingerprints)."""
from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import time

import pytest

import session_store


def _make_record(
    *,
    home_key: str = "home-a",
    session_id: str = "sess-1",
    acp_session_id: str = "acp-1",
    binary: str = "/usr/bin/agy",
    gemini_dir: str = "",
    cwd: str = "/tmp/work",
    config_fp: str = "cfg-1",
    system_prompt_fp: str = "sys-1",
    committed_history_count: int = 2,
    committed_transcript_fp: str = "tx-1",
    committed_last_assistant_fp: str = "asst-1",
    created_at: float | None = None,
    last_used_at: float | None = None,
) -> session_store.SessionRecord:
    now = time.time()
    return session_store.SessionRecord(
        home_key=home_key,
        session_id=session_id,
        acp_session_id=acp_session_id,
        binary=binary,
        gemini_dir=gemini_dir,
        cwd=cwd,
        config_fp=config_fp,
        system_prompt_fp=system_prompt_fp,
        committed_history_count=committed_history_count,
        committed_transcript_fp=committed_transcript_fp,
        committed_last_assistant_fp=committed_last_assistant_fp,
        created_at=now if created_at is None else created_at,
        last_used_at=now if last_used_at is None else last_used_at,
    )


class TestSessionStorePersistence:
    def test_save_load_delete_roundtrip_and_posix_permissions(self, tmp_path: Path) -> None:
        hermes_home = tmp_path / "hermes-home"
        store = session_store.SessionStore(hermes_home)

        # Loading/deleting before DB creation does not create an empty database file.
        assert store.load("home-a", "sess-1") is None
        store.delete("home-a", "sess-1")
        assert not store.db_path.exists()

        now = time.time()
        rec1 = _make_record(created_at=now - 50, last_used_at=now - 10)
        store.save(rec1)

        assert store.db_path == hermes_home / "cache" / "antigravity-acp" / "sessions.sqlite3"
        assert store.db_path.is_file()
        if os.name != "nt":
            assert (store.db_dir.stat().st_mode & 0o777) == 0o700
            assert (store.db_path.stat().st_mode & 0o777) == 0o600

        # Confirm WAL mode is active
        conn = sqlite3.connect(str(store.db_path))
        try:
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(journal_mode).lower() == "wal"
        finally:
            conn.close()

        loaded = store.load("home-a", "sess-1")
        assert loaded == rec1

        # Updating same acp_session_id preserves original created_at while advancing last_used_at
        rec1_updated = _make_record(
            acp_session_id="acp-1",
            committed_history_count=4,
            committed_transcript_fp="tx-2",
            created_at=now,
            last_used_at=now,
        )
        store.save(rec1_updated)
        loaded_updated = store.load("home-a", "sess-1")
        assert loaded_updated is not None
        assert loaded_updated.committed_history_count == 4
        assert loaded_updated.committed_transcript_fp == "tx-2"
        assert loaded_updated.created_at == pytest.approx(rec1.created_at)
        assert loaded_updated.last_used_at == pytest.approx(now)

        # Replacing with a new acp_session_id resets created_at
        rec_new = _make_record(
            acp_session_id="acp-2",
            committed_history_count=2,
            created_at=now + 5,
            last_used_at=now + 5,
        )
        store.save(rec_new)
        loaded_new = store.load("home-a", "sess-1")
        assert loaded_new is not None
        assert loaded_new.acp_session_id == "acp-2"
        assert loaded_new.created_at == pytest.approx(now + 5)

        store.delete("home-a", "sess-1")
        assert store.load("home-a", "sess-1") is None

    def test_ttl_and_max_rows_pruning_per_home(self, tmp_path: Path) -> None:
        hermes_home = tmp_path / "hermes-home"
        store = session_store.SessionStore(
            hermes_home,
            max_age_seconds=3600.0,
            max_rows_per_home=3,
        )
        now = time.time()

        # Insert an expired row for another home and an expired row for home-a
        store.save(_make_record(home_key="home-other", session_id="s-other-live", last_used_at=now - 5))
        store.save(_make_record(home_key="home-a", session_id="s-expired", last_used_at=now - 7200))
        assert store.load("home-a", "s-expired") is None

        # Insert 5 fresh rows for home-a with strictly increasing timestamps; only newest 3 survive
        for idx in range(5):
            store.save(
                _make_record(
                    home_key="home-a",
                    session_id=f"s-{idx}",
                    acp_session_id=f"acp-{idx}",
                    last_used_at=now - (50 - idx * 5),
                )
            )

        assert store.load("home-a", "s-0") is None
        assert store.load("home-a", "s-1") is None
        assert store.load("home-a", "s-2") is not None
        assert store.load("home-a", "s-3") is not None
        assert store.load("home-a", "s-4") is not None
        # Other home's live row is untouched by home-a's per-home cap
        assert store.load("home-other", "s-other-live") is not None

        # Loading a row that ages past max_age_seconds returns None and removes it
        short_ttl_store = session_store.SessionStore(hermes_home, max_age_seconds=1.0)
        assert short_ttl_store.load("home-a", "s-2") is None

    def test_unwritable_disk_or_sqlite_failure_degrades_gracefully(self, tmp_path: Path) -> None:
        # Place a regular file where `cache` directory would be created -> mkdir fails with FileExistsError/NotADirectoryError
        blocked_home = tmp_path / "blocked-home"
        blocked_home.mkdir()
        (blocked_home / "cache").write_text("not-a-directory", encoding="utf-8")

        store = session_store.SessionStore(blocked_home)
        # None of these may raise
        store.save(_make_record())
        assert store.load("home-a", "sess-1") is None
        store.delete("home-a", "sess-1")

        # Corrupt SQLite file also degrades gracefully
        corrupt_home = tmp_path / "corrupt-home"
        corrupt_store = session_store.SessionStore(corrupt_home)
        corrupt_store.db_dir.mkdir(parents=True, exist_ok=True)
        corrupt_store.db_path.write_bytes(b"not a valid sqlite database!!!")
        assert corrupt_store.load("home-a", "sess-1") is None
        corrupt_store.save(_make_record())
        corrupt_store.delete("home-a", "sess-1")


class TestTranscriptFingerprint:
    def test_stability_and_mutation_detection(self) -> None:
        base = [
            {"role": "system", "content": "System prompt v1"},
            {"role": "user", "content": "Hello world"},
            {"role": "assistant", "content": "Hi there!", "reasoning_content": "thought 1", "message_id": 10},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "Second answer"},
        ]
        # Identical non-system messages with different system prompt / extra metadata produce identical hash
        equivalent = [
            {"role": "developer", "content": "Different system prompt"},
            {"role": "user", "content": "  Hello world  "},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": [{"type": "text", "text": "Second question"}]},
            {"role": "assistant", "content": "Second answer", "timestamp": 123456},
        ]
        fp_base = session_store.transcript_fingerprint(base)
        assert fp_base
        assert len(fp_base) == 64
        assert session_store.transcript_fingerprint(equivalent) == fp_base

        # Empty or system-only messages return ""
        assert session_store.transcript_fingerprint([]) == ""
        assert session_store.transcript_fingerprint([{"role": "system", "content": "only sys"}]) == ""

        # /rewind (truncated history) changes hash
        rewound = base[:3]
        assert session_store.transcript_fingerprint(rewound) != fp_base

        # In-place /compact (same length, altered earlier summary) changes hash
        compacted = [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "assistant", "content": "Acknowledged"},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "Second answer"},
        ]
        assert session_store.transcript_fingerprint(compacted) != fp_base

        # Mid-history edit (same count and same last assistant reply!) still changes hash
        mid_edited = [
            {"role": "user", "content": "Hello edited world"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "Second answer"},
        ]
        assert session_store.transcript_fingerprint(mid_edited) != fp_base

        # Provider detour with tool_calls / tool messages changes hash
        detour = [
            {"role": "user", "content": "Hello world"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc1", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"a"}'}}
                ],
            },
            {"role": "tool", "name": "web_search", "tool_call_id": "tc1", "content": "result A"},
            {"role": "assistant", "content": "Second answer"},
        ]
        detour_changed_arg = [
            detour[0],
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc1", "type": "function", "function": {"name": "web_search", "arguments": '{"q":"b"}'}}
                ],
            },
            detour[2],
            detour[3],
        ]
        assert session_store.transcript_fingerprint(detour) != fp_base
        assert session_store.transcript_fingerprint(detour) != session_store.transcript_fingerprint(detour_changed_arg)

        # Multimodal images hash deterministically and detect image changes
        img_a = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ]
        img_b = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
                ],
            }
        ]
        assert session_store.transcript_fingerprint(img_a) != session_store.transcript_fingerprint(img_b)

        # Framing prevents boundary collisions
        split_one = [{"role": "user", "content": "a\nb"}]
        split_two = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        assert session_store.transcript_fingerprint(split_one) != session_store.transcript_fingerprint(split_two)
