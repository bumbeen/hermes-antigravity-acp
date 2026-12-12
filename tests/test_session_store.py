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

    @pytest.mark.skipif(os.name == "nt", reason="POSIX file permission semantics")
    def test_enforces_0700_0600_on_preexisting_db_and_refuses_when_chmod_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        hermes_home = tmp_path / "preexisting-home"
        store = session_store.SessionStore(hermes_home)
        store.save(_make_record(acp_session_id="acp-pre-1"))

        # Simulate loose pre-existing permissions (0755 dir, 0644 file)
        store.db_dir.chmod(0o755)
        store.db_path.chmod(0o644)
        assert (store.db_dir.stat().st_mode & 0o777) == 0o755
        assert (store.db_path.stat().st_mode & 0o777) == 0o644

        # Subsequent save AND load tighten pre-existing permissions back to 0700 / 0600
        store.save(_make_record(acp_session_id="acp-pre-2"))
        assert (store.db_dir.stat().st_mode & 0o777) == 0o700
        assert (store.db_path.stat().st_mode & 0o777) == 0o600

        store.db_path.chmod(0o644)
        loaded = store.load("home-a", "sess-1")
        assert loaded is not None and loaded.acp_session_id == "acp-pre-2"
        assert (store.db_path.stat().st_mode & 0o777) == 0o600

        # If chmod raises PermissionError on sessions.sqlite3, log warning and REFUSE to persist
        orig_chmod = Path.chmod

        def _fail_db_chmod(self_path: Path, mode: int, *args: object, **kwargs: object) -> None:
            if self_path == store.db_path:
                raise PermissionError("simulated chmod denied")
            orig_chmod(self_path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "chmod", _fail_db_chmod)
        with caplog.at_level("WARNING"):
            store.save(_make_record(session_id="sess-refused", acp_session_id="acp-refused"))
        assert any("0600" in rec.message for rec in caplog.records)

        monkeypatch.setattr(Path, "chmod", orig_chmod)
        assert store.load("home-a", "sess-refused") is None

    def test_delete_cas_guards_and_expired_load_do_not_clobber_newer_row(self, tmp_path: Path) -> None:
        hermes_home = tmp_path / "cas-home"
        store = session_store.SessionStore(hermes_home, max_age_seconds=3600.0)
        now = time.time()
        t1 = now - 100.0
        t2 = now - 10.0

        store.save(_make_record(acp_session_id="acp-old", last_used_at=t1))
        store.save(_make_record(acp_session_id="acp-new", last_used_at=t2))

        # Stale acp_session_id delete MUST NOT wipe the newer row
        store.delete("home-a", "sess-1", expected_acp_session_id="acp-old")
        loaded = store.load("home-a", "sess-1")
        assert loaded is not None and loaded.acp_session_id == "acp-new"

        # Matching acp_session_id with stale last_used_at MUST NOT wipe the newer row
        store.delete("home-a", "sess-1", expected_acp_session_id="acp-new", expected_last_used_at=t1)
        loaded2 = store.load("home-a", "sess-1")
        assert loaded2 is not None and loaded2.acp_session_id == "acp-new"

        # Matching both acp_session_id and last_used_at deletes cleanly
        store.delete("home-a", "sess-1", expected_acp_session_id="acp-new", expected_last_used_at=t2)
        assert store.load("home-a", "sess-1") is None

        # Expired load deletes ONLY the exact expired row (CAS-guarded on acp_session_id + last_used_at)
        expired_t = now - 7200.0
        store.save(_make_record(session_id="sess-exp", acp_session_id="acp-exp", last_used_at=expired_t))
        assert store.load("home-a", "sess-exp") is None
        conn = sqlite3.connect(str(store.db_path))
        try:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM acp_sessions WHERE home_key = ? AND session_id = ?",
                ("home-a", "sess-exp"),
            ).fetchone()[0]
            assert cnt == 0
        finally:
            conn.close()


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

        # Multimodal images, input_image, audio/input_audio, and file/input_file all hash deterministically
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

        in_img_a = [{"role": "user", "content": [{"type": "input_image", "image_url": "/tmp/a.png"}]}]
        in_img_b = [{"role": "user", "content": [{"type": "input_image", "image_url": "/tmp/b.png"}]}]
        assert session_store.transcript_fingerprint(in_img_a) != ""
        assert session_store.transcript_fingerprint(in_img_a) != session_store.transcript_fingerprint(in_img_b)

        audio_a = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAA", "format": "wav"}}]}]
        audio_b = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "BBB", "format": "wav"}}]}]
        audio_c = [{"role": "user", "content": [{"type": "audio", "data": "AAA", "mimeType": "audio/ogg"}]}]
        assert session_store.transcript_fingerprint(audio_a) != session_store.transcript_fingerprint(audio_b)
        assert session_store.transcript_fingerprint(audio_a) != session_store.transcript_fingerprint(audio_c)

        file_a = [{"role": "user", "content": [{"type": "file", "file": {"filename": "a.pdf", "file_data": "AAA"}}]}]
        file_b = [{"role": "user", "content": [{"type": "file", "file": {"filename": "a.pdf", "file_data": "BBB"}}]}]
        file_c = [{"role": "user", "content": [{"type": "input_file", "filename": "b.pdf", "file_id": "f-1"}]}]
        assert session_store.transcript_fingerprint(file_a) != session_store.transcript_fingerprint(file_b)
        assert session_store.transcript_fingerprint(file_a) != session_store.transcript_fingerprint(file_c)

        # Framing prevents boundary collisions
        split_one = [{"role": "user", "content": "a\nb"}]
        split_two = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        assert session_store.transcript_fingerprint(split_one) != session_store.transcript_fingerprint(split_two)
