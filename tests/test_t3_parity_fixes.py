"""T3 Code Antigravity parity pack: real-world ``agy`` quirks found in T3 Code's adapter.

Covers: ``stopReason: "refusal"`` as quota exhaustion (#1), upstream errors hidden in agy's
session DB (#2), ``interaction_*`` questions routed to clarify (#4), ``update_steps`` checklists
(#5), native ``generate_image`` attachments (#6), the open-tool inactivity pause (#7), throwaway
session-file cleanup (#8), shell tool previews (#9), stray stdout lines (#10), and post-settle
logging (#3). Turn-level tests drive the real client against ``tests/fake_agy.py`` processes.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
from pathlib import Path
import shlex
import sqlite3
import stat
import sys
from types import SimpleNamespace
from typing import Any
import uuid

import pytest

from agent.error_classifier import FailoverReason
from agent.error_classifier import classify_api_error as hermes_classify_api_error
from tools.todo_tool import TodoStore

import acp_protocol
import agy_session_db
import client as acp_client_mod
import config as plugin_config
import permissions
import providers
import session_pool as pool_mod
import session_store

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
MODEL = "gemini-4-neon"
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _load_plugin_init() -> Any:
    mod_name = "hermes_antigravity_acp_t3_parity_test_init"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, PLUGIN_ROOT / "__init__.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _data_root(home: Path) -> Path:
    return home / ".gemini" / "antigravity-cli"


def _make_steps_db(path: Path, steps: list[tuple[int, int, bytes | None, bytes | None]]) -> None:
    """``steps(idx, step_type, error_details, step_payload)`` shaped like agy 1.5.30's table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS steps (idx integer, step_type integer NOT NULL DEFAULT 0, "
            "status integer NOT NULL DEFAULT 0, has_subtrajectory numeric NOT NULL DEFAULT false, "
            "metadata blob, error_details blob, permissions blob, task_details blob, render_info blob, "
            "step_payload blob, step_format integer NOT NULL DEFAULT 0, PRIMARY KEY (idx))"
        )
        conn.executemany(
            "INSERT INTO steps (idx, step_type, error_details, step_payload) VALUES (?, ?, ?, ?)", steps
        )
        conn.commit()
    finally:
        conn.close()


def _turn_outcome(tmp: Path, sid: str, new_steps: list[tuple[int, bytes | None, bytes | None]]) -> Any:
    """Mark a 2-step log, append this turn's steps, then classify an ``end_turn``."""
    root = _data_root(tmp)
    db = root / "conversations" / f"{sid}.db"
    _make_steps_db(db, [(0, 14, None, b"old user"), (1, 15, None, b"old answer")])
    mark = agy_session_db.mark_session_log(root, sid)
    assert mark is not None and mark.start_index == 1
    _make_steps_db(db, [(2 + i, t, d, p) for i, (t, d, p) in enumerate(new_steps)])
    return agy_session_db.classify_turn_failure("end_turn", agy_session_db.read_last_step(mark))


QUOTA_PAYLOAD = (
    "Error 429, Message: Quota exhausted for test model., Status: RESOURCE_EXHAUSTED, Details: "
    "[map[@type:type.googleapis.com/google.rpc.ErrorInfo domain:googleapis.com metadata:"
    "map[quotaResetDelay:3600s quotaResetTimeStamp:soon] reason:QUOTA_EXHAUSTED]]\n"
    "goroutine 1 [running]:\n\t/Users/example/private/agy/main.go:42"
)


# ── #2: session DB reader + classification ───────────────────────────────────


class TestSessionDbOutcome:
    def test_quota_exhausted_step_extracts_reset_and_never_leaks_payload(self, tmp_path: Path) -> None:
        failure = _turn_outcome(tmp_path, "s-quota", [(14, None, b"u"), (17, None, QUOTA_PAYLOAD.encode())])
        assert failure is not None and failure.kind == "quota_exhausted"
        assert failure.reset_after_seconds == 3600.0 and "resets in 1h" in failure.message
        assert failure.retryable is False and failure.status_code == 429
        assert "/Users/" not in failure.message and "goroutine" not in failure.message

    def test_http_status_line_is_clamped_before_protobuf_bytes_and_paths(self, tmp_path: Path) -> None:
        payload = b"Error 502, Message: upstream failed, Status: 502 Bad Gateway\x12\x30/Users/alice/secret/file.go"
        failure = _turn_outcome(tmp_path, "s-proto", [(14, None, b"u"), (17, None, payload)])
        assert failure is not None and failure.kind == "server_error"
        assert failure.code == "502 Bad Gateway"
        assert "(502 502 Bad Gateway)" in failure.message
        assert "/Users/" not in failure.message and "secret" not in failure.message
        assert not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in failure.message)

    def test_error_details_column_is_read_too(self, tmp_path: Path) -> None:
        failure = _turn_outcome(tmp_path, "s-details", [(17, QUOTA_PAYLOAD.encode(), b"\x0a\x02pb")])
        assert failure is not None and failure.kind == "quota_exhausted"

    @pytest.mark.parametrize(
        ("payload", "kind", "status", "retryable"),
        [
            (
                "Error 429, Message: Resource has been exhausted (e.g. check quota)., Status: "
                "RESOURCE_EXHAUSTED, Details: [map[@type:type.googleapis.com/google.rpc.RetryInfo retryDelay:42s]]",
                "rate_limited", 429, True,
            ),
            ("RESOURCE_EXHAUSTED (code 429): Individual quota reached. Resets in 4m42s.", "rate_limited", 429, True),
            (
                "Error 502, Message: Bad Gateway: Failed to connect to backend API, Status: 502 Bad Gateway, Details: []",
                "server_error", 502, True,
            ),
            ("Error 503, Message: The service is unavailable., Status: UNAVAILABLE, Details: []", "server_error", 503, True),
            (
                'Error 400, Message: {"type":"error","error":{"message":"messages.1.content.0.thinking.signature: '
                'Field required"}}, Status: INVALID_ARGUMENT, Details: []',
                "invalid_thinking_signature", 500, True,
            ),
            ("Error 400, Message: Request contains an invalid argument., Status: INVALID_ARGUMENT, Details: []",
             "provider_error", 400, False),
            ("panic: something unrecognized happened", "provider_error", None, False),
        ],
    )
    def test_error_patterns(self, tmp_path: Path, payload: str, kind: str, status: int | None, retryable: bool) -> None:
        failure = _turn_outcome(tmp_path, "s-pat", [(14, None, b"u"), (17, None, payload.encode())])
        assert failure is not None
        assert (failure.kind, failure.status_code, failure.retryable) == (kind, status, retryable)
        if kind == "invalid_thinking_signature":
            assert failure.needs_fresh_session is True

    def test_rate_limit_reset_delays(self, tmp_path: Path) -> None:
        f1 = _turn_outcome(tmp_path / "a", "s1", [(17, None, b"RESOURCE_EXHAUSTED (code 429): x. Resets in 4m42s.")])
        assert f1.reset_after_seconds == 282.0 and "retry in 4m42s" in f1.message

    def test_404_is_transient_only_after_the_model_answered(self, tmp_path: Path) -> None:
        nf = b"Error 404, Message: Requested entity was not found., Status: NOT_FOUND, Details: []"
        after = _turn_outcome(tmp_path / "a", "s-404a", [(14, None, b"u"), (15, None, b"a"), (17, None, nf)])
        before = _turn_outcome(tmp_path / "b", "s-404b", [(14, None, b"u"), (17, None, nf)])
        assert (after.kind, after.retryable) == ("transient_not_found", True)
        assert (before.kind, before.retryable) == ("provider_error", False)

    def test_healthy_turn_and_earlier_errors_are_not_failures(self, tmp_path: Path) -> None:
        assert _turn_outcome(tmp_path / "a", "s-ok", [(14, None, b"u"), (15, None, b"a")]) is None
        # An error step the model recovered from (not the last step) does not fail the turn.
        recovered = [(14, None, b"u"), (17, None, QUOTA_PAYLOAD.encode()), (15, None, b"a")]
        assert _turn_outcome(tmp_path / "b", "s-rec", recovered) is None

    def test_typed_refusal_distinguishes_quota_from_ordinary_refusal(self) -> None:
        # Bare/content refusal without quota evidence is NOT treated as quota exhaustion.
        assert agy_session_db.classify_turn_failure("refusal", None) is None
        assert agy_session_db.classify_turn_failure("refusal", None, "I cannot assist with that.") is None
        # Quota refusal prefix with stopReason=refusal IS quota exhaustion.
        failure = agy_session_db.classify_turn_failure(
            "refusal",
            None,
            "Usage Limit Reached: You have reached your current quota. Resets in 4m42s.",
        )
        assert failure is not None and failure.kind == "quota_exhausted"
        assert "stopReason=refusal" in failure.message
        assert failure.reset_after_seconds == 282.0
        assert agy_session_db.classify_turn_failure("end_turn", None) is None

    def test_new_session_file_created_by_the_prompt_is_read(self, tmp_path: Path) -> None:
        root = _data_root(tmp_path)
        (root / "conversations").mkdir(parents=True)
        mark = agy_session_db.mark_session_log(root, "s-new")
        assert mark is not None and mark.start_index == -1 and mark.identity is None
        _make_steps_db(root / "conversations" / "s-new.db", [(0, 14, None, b"u"), (1, 17, None, QUOTA_PAYLOAD.encode())])
        failure = agy_session_db.classify_turn_failure("end_turn", agy_session_db.read_last_step(mark))
        assert failure is not None and failure.kind == "quota_exhausted"

    def test_fail_safe_links_corruption_schema_and_swaps(self, tmp_path: Path) -> None:
        root = _data_root(tmp_path)
        conv = root / "conversations"
        _make_steps_db(tmp_path / "elsewhere.db", [(0, 17, None, QUOTA_PAYLOAD.encode())])
        conv.mkdir(parents=True)
        (conv / "s-link.db").symlink_to(tmp_path / "elsewhere.db")
        assert agy_session_db.mark_session_log(root, "s-link") is None
        (conv / "s-corrupt.db").write_bytes(b"this is not sqlite" * 100)
        assert agy_session_db.mark_session_log(root, "s-corrupt") is None
        conn = sqlite3.connect(conv / "s-schema.db")
        conn.execute("CREATE TABLE other (x)")
        conn.commit()
        conn.close()
        assert agy_session_db.mark_session_log(root, "s-schema") is None
        assert agy_session_db.mark_session_log(root, "../escape") is None
        assert agy_session_db.mark_session_log(None, "s") is None
        assert agy_session_db.mark_session_log(tmp_path / "missing-root", "s") is None
        # A file swapped for another between the mark and the read is never trusted.
        _make_steps_db(conv / "s-swap.db", [(0, 14, None, b"u")])
        mark = agy_session_db.mark_session_log(root, "s-swap")
        assert mark is not None
        os.unlink(conv / "s-swap.db")
        _make_steps_db(conv / "s-swap.db", [(0, 14, None, b"u"), (1, 17, None, QUOTA_PAYLOAD.encode())])
        assert agy_session_db.read_last_step(mark) is None

    def test_symlinked_conversations_dir_is_refused(self, tmp_path: Path) -> None:
        root = _data_root(tmp_path)
        real = tmp_path / "real-conv"
        _make_steps_db(real / "s1.db", [(0, 14, None, b"u")])
        root.mkdir(parents=True)
        (root / "conversations").symlink_to(real, target_is_directory=True)
        assert agy_session_db.mark_session_log(root, "s1") is None


# ── #8: throwaway session cleanup ────────────────────────────────────────────


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        out.append(byte | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _ld(field_no: int, data: bytes) -> bytes:
    return _varint((field_no << 3) | 2) + _varint(len(data)) + data


def _trajectory_blob(sid: str, *workspaces: str) -> bytes:
    blob = b""
    for ws in workspaces:
        blob += _ld(1, _ld(1, Path(ws).as_uri().encode()))
    blob += _varint((3 << 3) | 0) + _varint(7)  # an unrelated varint field
    blob += _ld(6, sid.encode())
    for ws in workspaces:
        blob += _ld(7, Path(ws).as_uri().encode())
    return blob


def _make_session_files(root: Path, sid: str, blob: bytes | None) -> list[Path]:
    conv = root / "conversations"
    db = conv / f"{sid}.db"
    _make_steps_db(db, [(0, 14, None, b"u")])
    if blob is not None:
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE trajectory_metadata_blob (id text DEFAULT 'main', data blob, PRIMARY KEY (id))")
        conn.execute("INSERT INTO trajectory_metadata_blob (data) VALUES (?)", (blob,))
        conn.commit()
        conn.close()
    for suffix in (".db-wal", ".db-shm"):
        (conv / f"{sid}{suffix}").write_bytes(b"x")
    brain = root / "brain" / sid
    brain.mkdir(parents=True)
    (brain / "notes.md").write_text("n", encoding="utf-8")
    annotation = root / "annotations" / f"{sid}.pbtxt"
    annotation.parent.mkdir(parents=True, exist_ok=True)
    annotation.write_text("a", encoding="utf-8")
    return [db, conv / f"{sid}.db-wal", conv / f"{sid}.db-shm", brain, annotation]


class TestThrowawaySessionCleanup:
    def test_owned_temp_session_files_are_removed(self, tmp_path: Path) -> None:
        root = _data_root(tmp_path / "home")
        owned = tmp_path / "hermes-agy-aux-x"
        owned.mkdir()
        sid = str(uuid.uuid4())
        files = _make_session_files(root, sid, _trajectory_blob(sid, str(owned)))
        assert agy_session_db.remove_throwaway_session_files(root, sid, owned) is True
        assert not any(p.exists() for p in files)

    def test_foreign_workspace_symlinks_and_bad_ids_are_never_touched(self, tmp_path: Path) -> None:
        root = _data_root(tmp_path / "home")
        owned = tmp_path / "owned"
        owned.mkdir()
        other = tmp_path / "users-real-project"
        other.mkdir()
        sid = str(uuid.uuid4())
        files = _make_session_files(root, sid, _trajectory_blob(sid, str(other)))
        assert agy_session_db.remove_throwaway_session_files(root, sid, owned) is False
        # Mixed workspaces (one of them foreign) are refused too.
        sid2 = str(uuid.uuid4())
        files2 = _make_session_files(root, sid2, _trajectory_blob(sid2, str(owned), str(other)))
        assert agy_session_db.remove_throwaway_session_files(root, sid2, owned) is False
        # A blob naming another session id is refused.
        sid3 = str(uuid.uuid4())
        files3 = _make_session_files(root, sid3, _trajectory_blob(str(uuid.uuid4()), str(owned)))
        assert agy_session_db.remove_throwaway_session_files(root, sid3, owned) is False
        # No ownership metadata at all.
        sid4 = str(uuid.uuid4())
        files4 = _make_session_files(root, sid4, None)
        assert agy_session_db.remove_throwaway_session_files(root, sid4, owned) is False
        assert all(p.exists() for p in (*files, *files2, *files3, *files4))
        assert agy_session_db.remove_throwaway_session_files(root, "fake-sess-1", owned) is False
        assert agy_session_db.remove_throwaway_session_files(root, f"../{sid}", owned) is False

    def test_symlinked_session_db_is_refused(self, tmp_path: Path) -> None:
        root = _data_root(tmp_path / "home")
        owned = tmp_path / "owned"
        owned.mkdir()
        sid = str(uuid.uuid4())
        target = tmp_path / "victim.db"
        _make_session_files(root, sid, _trajectory_blob(sid, str(owned)))
        db = root / "conversations" / f"{sid}.db"
        db.rename(target)
        db.symlink_to(target)
        assert agy_session_db.remove_throwaway_session_files(root, sid, owned) is False
        assert target.exists() and db.is_symlink()

    def test_meta_sidecar_ownership(self, tmp_path: Path) -> None:
        root = _data_root(tmp_path / "home")
        owned = tmp_path / "owned"
        owned.mkdir()
        sid = str(uuid.uuid4())
        files = _make_session_files(root, sid, None)
        meta = root / "conversations" / f"{sid}.meta"
        meta.write_text(json.dumps({"cwd": str(tmp_path / "elsewhere")}), encoding="utf-8")
        assert agy_session_db.remove_throwaway_session_files(root, sid, owned) is False
        meta.write_text(json.dumps({"cwd": str(owned)}), encoding="utf-8")
        assert agy_session_db.remove_throwaway_session_files(root, sid, owned) is True
        assert not meta.exists() and not any(p.exists() for p in files)


# ── #9 / #4 / #5 helpers ─────────────────────────────────────────────────────


class TestPreviewAndQuestionHelpers:
    def test_shell_output_preview_keeps_tail_and_exit_code(self) -> None:
        call = {"rawOutput": {"combinedOutput": "start\n" + "x" * 500 + "\nFINAL LINE\n", "exitCode": 2}}
        preview = acp_protocol._extract_result_preview(call, limit=80)
        assert preview.endswith("FINAL LINE [exit 2]") and preview.startswith("…")
        assert len(preview) <= 80
        assert acp_protocol._extract_result_preview({"rawOutput": {"exitCode": 0}}) == "[exit 0]"
        # Without native shell fields the generic preview still applies.
        assert acp_protocol._extract_result_preview({"rawOutput": {"output": "hi"}}) == "hi"
        assert acp_protocol._extract_tool_summary({"rawInput": {"CommandLine": "ls -la", "Cwd": "/w"}}) == "ls -la"

    def test_interaction_question_extraction(self) -> None:
        call = {"toolCallId": "interaction_1", "title": "  Pick\none  "}
        options = [
            {"optionId": "a", "name": "Same", "kind": "allow_once"},
            {"optionId": "b", "name": "Same", "kind": "allow_once"},
            {"optionId": "c", "name": "", "kind": "reject_once"},
        ]
        q = acp_protocol.extract_interaction_question(call, options)
        assert q == {
            "id": "interaction_1",
            "question": "Pick one",
            "options": [
                {"optionId": "a", "label": "Same"},
                {"optionId": "b", "label": "Same (2)"},
                {"optionId": "c", "label": "c"},
            ],
        }
        assert acp_protocol.extract_interaction_question({"toolCallId": "perm-1"}, options) is None
        assert acp_protocol.extract_interaction_question(call, [{"optionId": "a"}, {"optionId": "a"}]) is None

    def test_interaction_answer_maps_back_to_exact_option_id(self) -> None:
        question = {"id": "interaction_1", "question": "Which DB?", "options": [
            {"optionId": "o1", "label": "PostgreSQL"}, {"optionId": "o2", "label": "SQLite"},
        ]}
        asked: list[Any] = []

        def _clarify(answer: Any) -> Any:
            def _cb(questions: list[dict[str, Any]]) -> dict[str, Any]:
                asked.append(questions)
                return {"outcome": "submitted", "answers": {"q0": answer}}
            return _cb

        agent = SimpleNamespace(clarify_callback=_clarify("SQLite"))
        assert permissions.handle_interaction_question_sync(question, agent) == "o2"
        assert asked[0][0]["choices"] == ["PostgreSQL", "SQLite"]
        assert permissions.handle_interaction_question_sync(question, SimpleNamespace(clarify_callback=_clarify("1"))) == "o1"
        assert permissions.handle_interaction_question_sync(question, SimpleNamespace(clarify_callback=_clarify("Oracle"))) is None
        cancelled = SimpleNamespace(clarify_callback=lambda qs: {"outcome": "cancelled"})
        assert permissions.handle_interaction_question_sync(question, cancelled) is None
        assert permissions.handle_interaction_question_sync(question, SimpleNamespace()) is None
        secret = {**question, "question": "What is your API key?"}
        never = SimpleNamespace(clarify_callback=lambda qs: pytest.fail("secret question reached clarify"))
        assert permissions.handle_interaction_question_sync(secret, never) is None

    def test_recommended_label_answer_selects_its_option(self) -> None:
        match = permissions._match_interaction_answer
        # agy's own label carries "(Recommended)": clicking it must select it, never cancel.
        carried = [{"optionId": "opt-pg", "label": "PostgreSQL (Recommended)"}, {"optionId": "opt-sq", "label": "SQLite"}]
        assert match("PostgreSQL (Recommended)", carried) == "opt-pg"
        assert match("postgresql (recommended)", carried) == "opt-pg"
        # The UI appended "(Recommended)" to a plain label: the suffix is stripped as before.
        plain = [{"optionId": "opt-pg", "label": "PostgreSQL"}, {"optionId": "opt-sq", "label": "SQLite"}]
        assert match("PostgreSQL (Recommended)", plain) == "opt-pg"
        assert match("2", plain) == "opt-sq"

    @pytest.mark.parametrize(
        ("tail", "secret"),
        [
            ("Authorization: Bearer abcdefSECRETTOKEN0123456789xyz", "SECRETTOKEN"),
            ("export API_KEY=zzzSECRETVALUE0123456789abcdef", "SECRETVALUE"),
            ("cloning https://deploy:hunter2SECRETPW@git.example.com/repo.git", "hunter2SECRETPW"),
        ],
    )
    def test_shell_preview_redacts_secrets_straddling_the_tail_slice(self, tail: str, secret: str) -> None:
        output = "x" * 3000 + " " + tail
        for limit in range(20, 90, 3):
            preview = acp_protocol._shell_output_preview({"combinedOutput": output, "exitCode": 0}, limit)
            assert preview.endswith("[exit 0]")
            assert secret not in preview and secret[3:9] not in preview, (limit, preview)

    def test_windows_percent_encoded_drive_file_uri(self) -> None:
        to_path = agy_session_db._file_uri_to_path
        assert to_path("file:///c%3A/Users/test/tmp", windows=True) == "c:\\Users\\test\\tmp"
        assert to_path("file:///C:/Users/test/tmp", windows=True) == "C:\\Users\\test\\tmp"
        assert to_path("file:///tmp/example%20dir", windows=False) == "/tmp/example dir"
        assert to_path("file://otherhost/share/x", windows=True) is None


# ── turn-level tests against fake agy ────────────────────────────────────────


def _run_turn(
    fake: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    prompt: str,
    *,
    agent: Any = None,
    session_id: str = "t3-parity",
    pool: pool_mod.ACPSessionPool | None = None,
    history: list[dict[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    """One streamed turn; returns (final content, streamed deltas). Raises the turn's error."""
    agent = agent or SimpleNamespace(session_id=session_id, platform="cli", _memory_store=None, _memory_manager=None)
    monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent)
    own_pool = pool is None
    pool = pool or pool_mod.ACPSessionPool()
    deltas: list[str] = []
    try:
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
        final: Any = None
        for chunk in client.chat.completions.create(
            model=MODEL,
            messages=[*(history or []), {"role": "user", "content": prompt}],
            stream=True,
            _acp_session_id=session_id,
        ):
            if chunk.choices and chunk.choices[0].delta.content:
                deltas.append(chunk.choices[0].delta.content)
            if getattr(chunk, "_response", None) is not None:
                final = chunk._response
        assert final is not None
        return str(final.choices[0].message.content), deltas
    finally:
        if own_pool:
            pool.shutdown_all_sync()


def _quota_payload(gemini_remaining: float) -> dict[str, Any]:
    group = {
        "name": "Gemini Models",
        "description": "Models within this group: Gemini 4 Neon, Gemini 4 Carbon, Gemini 4 Hydrogen",
        "buckets": [{"id": "gemini-weekly", "name": "Weekly Limit Remaining", "window": "weekly",
                     "remaining_fraction": gemini_remaining, "reset_time": "2099-01-01T00:00:00Z"}],
    }
    return {"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": [group]}}}


def _agy_with_usage(tmp_path: Path, fake: dict[str, Any], payload: dict[str, Any] | None) -> str:
    """A bash `agy`: `usage --json` prints *payload* (fails when None); anything else runs fake agy."""
    root = tmp_path / f"agy-usage-{uuid.uuid4().hex[:6]}"
    root.mkdir()
    payload_file = root / "usage.json"
    payload_file.write_text(json.dumps(payload or {}), encoding="utf-8")
    usage_branch = f"  cat {shlex.quote(str(payload_file))}\n  exit 0\n" if payload is not None else "  exit 1\n"
    script = (
        "#!/usr/bin/env bash\n"
        "if [ \"$1\" = \"usage\" ]; then\n"
        f"{usage_branch}"
        "fi\n"
        f"exec {shlex.quote(str(fake['binary']))} \"$@\"\n"
    )
    binary = root / "agy"
    binary.write_text(script, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    return str(binary)


@pytest.fixture(autouse=True)
def _clear_quota_cache() -> Any:
    for name, mod in list(sys.modules.items()):
        if mod is not None and (name == "quota" or name.endswith(".quota")) and hasattr(mod, "clear_quota_cache"):
            mod.clear_quota_cache()
    yield


class TestRefusalIsQuota:
    def test_refusal_after_partial_text_raises_outcome_error_not_mid_turn_or_content_filter(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        fake = make_fake_agy(name="agy-refusal")
        with pytest.raises(acp_protocol.AntigravityTurnOutcomeError) as info:
            _run_turn(fake, monkeypatch, "@@refusal")
        assert not isinstance(info.value, acp_client_mod.AntigravityMidTurnError)
        assert info.value.agy_outcome == "quota_exhausted"
        assert acp_client_mod._map_finish_reason("refusal") == "content_filter"

        # Unconfirmed by `agy usage` (it fails): still a no-fallback plan limit.
        mod = _load_plugin_init()
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", _agy_with_usage(tmp_path, fake, None))
        verdict = mod.classify_api_error(info.value, model=MODEL)
        assert verdict["reason"] == "billing" and verdict["should_fallback"] is False
        assert verdict["error_context"]["usage_window"] is True
        assert "skipped provider fallback" in verdict["error_context"]["display_message"]

    def test_refusal_through_hermes_classifier_uses_plan_limit_verdict(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        fake = make_fake_agy(name="agy-refusal-hermes")
        with pytest.raises(acp_protocol.AntigravityTurnOutcomeError) as info:
            _run_turn(fake, monkeypatch, "@@refusal")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", _agy_with_usage(tmp_path, fake, _quota_payload(0.0)))
        dest = isolated_hermes_env["hermes_home"] / "plugins" / "model-providers" / "antigravity-acp"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(PLUGIN_ROOT)
        providers.refresh_bound_home()
        assert providers.get_provider_profile("antigravity-acp") is not None
        verdict = hermes_classify_api_error(info.value, provider="antigravity-acp", model=MODEL)
        assert verdict.reason is FailoverReason.billing
        assert verdict.should_fallback is False and verdict.retryable is False
        assert verdict.error_context["usage_window"] is True
        assert "Gemini group's weekly quota" in verdict.error_context["display_message"]


class TestSessionDbErrorsThroughClient:
    @pytest.mark.parametrize(
        ("kind", "outcome", "reason", "retryable", "fallback"),
        [
            ("quota", "quota_exhausted", "billing", False, False),
            ("rate", "rate_limited", "rate_limit", True, True),
            ("server", "server_error", "server_error", True, True),
            ("notfound_after", "transient_not_found", "server_error", True, True),
        ],
    )
    def test_error_step_behind_end_turn_is_raised_and_classified(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
        kind: str, outcome: str, reason: str, retryable: bool, fallback: bool,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        # A signed-in agy always has its conversations dir (the session DB is created per prompt).
        (_data_root(isolated_hermes_env["home"]) / "conversations").mkdir(parents=True)
        fake = make_fake_agy(name=f"agy-step-{kind}")
        with pytest.raises(acp_protocol.AntigravityTurnOutcomeError) as info:
            _run_turn(fake, monkeypatch, f"@@error_step {kind}", session_id=f"step-{kind}")
        assert info.value.agy_outcome == outcome
        assert "/Users/" not in str(info.value) and "goroutine" not in str(info.value)
        mod = _load_plugin_init()
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", _agy_with_usage(tmp_path, fake, None))
        verdict = mod.classify_api_error(info.value, model=MODEL)
        assert (verdict["reason"], verdict["retryable"], verdict["should_fallback"]) == (reason, retryable, fallback)

    def test_invalid_thinking_signature_drops_session_and_resume_record(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch, isolated_hermes_env: dict[str, Path],
    ) -> None:
        (_data_root(isolated_hermes_env["home"]) / "conversations").mkdir(parents=True)
        fake = make_fake_agy(name="agy-sig")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sig-session"
        key = (pool_mod.resolve_home_key(hermes_home), sid)
        pool = pool_mod.ACPSessionPool()
        try:
            first, _ = _run_turn(fake, monkeypatch, "hello", session_id=sid, pool=pool)
            assert session_store.SessionStore(hermes_home).load(*key) is not None
            history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": first}]
            with pytest.raises(acp_protocol.AntigravityTurnOutcomeError) as info:
                _run_turn(fake, monkeypatch, "@@error_step signature", session_id=sid, pool=pool, history=history)
            assert info.value.agy_outcome == "invalid_thinking_signature"
            assert info.value.needs_fresh_session is True
            assert session_store.SessionStore(hermes_home).load(*key) is None
            with pool._lock:
                assert key not in pool._sessions
            verdict = _load_plugin_init().classify_api_error(info.value, model=MODEL)
            assert verdict["retryable"] is True and verdict["should_fallback"] is False

            # The retry starts a fresh agy session (never resumes the bricked one).
            history2 = [*history, {"role": "user", "content": "@@error_step signature"}]
            _run_turn(fake, monkeypatch, "again", session_id=sid, pool=pool, history=history2)
            methods = [m.get("method") for m in fake["read_log"]()]
            assert "session/new" in methods and "session/resume" not in methods
        finally:
            pool.shutdown_all_sync()


class TestInteractionQuestions:
    @pytest.fixture
    def yolo(self, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        """Approvals bypassed (/yolo): any approval request would be auto-approved and recorded."""
        from approval import gate

        approvals: list[Any] = []
        monkeypatch.setattr(gate, "is_approval_bypass_active", lambda: True)

        def _approve(*args: Any, **kwargs: Any) -> dict[str, Any]:
            approvals.append((args, kwargs))
            return {"approved": True}

        monkeypatch.setattr(gate, "request_tool_approval", _approve)
        return approvals

    def test_question_goes_to_clarify_and_maps_to_option_id_under_yolo(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch, yolo: list[Any],
    ) -> None:
        fake = make_fake_agy(name="agy-question")
        asked: list[list[dict[str, Any]]] = []

        def _clarify(questions: list[dict[str, Any]]) -> dict[str, Any]:
            asked.append(questions)
            return {"outcome": "submitted", "answers": {"q0": "SQLite"}}

        agent = SimpleNamespace(session_id="q1", platform="discord", clarify_callback=_clarify,
                                _memory_store=None, _memory_manager=None)
        content, _ = _run_turn(fake, monkeypatch, "@@interaction", agent=agent, session_id="q1")
        assert 'ANSWER:{"outcome": {"optionId": "opt-sqlite", "outcome": "selected"}}' in content
        assert asked and asked[0][0]["choices"] == ["PostgreSQL", "SQLite", "Neither"]
        assert "Which database should I use?" in asked[0][0]["question"]
        assert yolo == []  # never treated as a tool approval

    def test_question_is_never_auto_answered_under_yolo(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch, yolo: list[Any],
    ) -> None:
        fake = make_fake_agy(name="agy-question-yolo")
        agent = SimpleNamespace(session_id="q2", platform="cli", _memory_store=None, _memory_manager=None)
        content, _ = _run_turn(fake, monkeypatch, "@@interaction", agent=agent, session_id="q2")
        assert 'ANSWER:{"outcome": {"outcome": "cancelled"}}' in content
        assert yolo == []


class TestUpdateStepsToTodoStore:
    def test_update_steps_calls_become_todo_revisions_without_tool_cards(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-steps")
        store = TodoStore()
        started: list[str] = []
        completed: list[tuple[str, str]] = []
        agent = SimpleNamespace(
            session_id="steps", platform="cli", _todo_store=store, _memory_store=None, _memory_manager=None,
            tool_start_callback=lambda cid, name, args: started.append(name),
            tool_complete_callback=lambda cid, name, args, res: completed.append((cid, name)),
        )
        content, _ = _run_turn(fake, monkeypatch, "@@update_steps", agent=agent, session_id="steps")
        assert "STEPS_DONE" in content
        todos = store.read()
        assert [(t["content"], t["status"]) for t in todos] == [
            ("Read the code", "completed"),
            ("Write the fix", "in_progress"),
        ]
        assert store.snapshot()["revision"] == 2
        assert started == []  # no raw-JSON update_steps tool cards
        assert [name for _, name in completed] == ["todo_list", "todo_list"]


class TestNativeImageAttach:
    def _agent(self, platform: str | None, sid: str) -> Any:
        return SimpleNamespace(session_id=sid, platform=platform, _memory_store=None, _memory_manager=None)

    def test_valid_png_is_attached_on_discord(self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path) -> None:
        image = tmp_path / "generated" / "red.png"
        image.parent.mkdir()
        image.write_bytes(PNG_BYTES)
        fake = make_fake_agy(name="agy-img")
        content, deltas = _run_turn(fake, monkeypatch, f"@@native_image {image}",
                                    agent=self._agent("discord", "img1"), session_id="img1")
        assert content.endswith(f"\nMEDIA:{image}")
        assert "".join(deltas) == content

    def test_image_path_validation_fails_closed(self, tmp_path: Path) -> None:
        good = tmp_path / "good.png"
        good.write_bytes(PNG_BYTES)
        fake_png = tmp_path / "fake.png"
        fake_png.write_text("not an image at all", encoding="utf-8")
        link = tmp_path / "link.png"
        link.symlink_to(good)
        big = tmp_path / "big.png"
        big.write_bytes(PNG_BYTES + b"\x00" * (acp_client_mod._MAX_LOCAL_IMAGE_BYTES + 1))
        svg = tmp_path / "x.svg"
        svg.write_bytes(PNG_BYTES)
        fifo = tmp_path / "pipe.png"
        os.mkfifo(fifo)
        validate = acp_client_mod.validate_native_image_path
        assert validate(str(good)) == str(good)
        for bad in (str(fake_png), str(link), str(big), str(svg), str(tmp_path / "nope.png"), "good.png",
                    str(tmp_path), "//server/share/x.png", str(fifo), None):
            assert validate(bad) is None, bad
        # Only a local path or local file:// URI leaves the protocol layer.
        native = acp_protocol._native_image_path
        tool = {"name": "generate_image", "title": "Generating image", "kind": "other"}
        assert native({**tool, "rawOutput": {"imagePath": good.as_uri()}}) == str(good)
        assert native({**tool, "rawOutput": {"imagePath": "https://example.com/x.png"}}) == ""
        assert native({**tool, "rawOutput": {"imagePath": "file://otherhost/x.png"}}) == ""

    @pytest.mark.parametrize(
        "call",
        [
            {"kind": "mcp", "name": "generate_image"},
            {"name": "mcp_flow_generate_image", "title": "Generating image"},
            {"name": "call_mcp_tool", "title": "Generate image",
             "rawInput": {"ServerName": "flow", "ToolName": "generate_image"}},
            {"name": "generate_image", "rawInput": {"ServerName": "flow", "ToolName": "generate_image"}},
            {"name": "read_file", "title": "Reading file", "kind": "read"},
            {"title": "Running tool"},
        ],
    )
    def test_image_path_from_any_other_tool_is_not_attached(self, tmp_path: Path, call: dict[str, Any]) -> None:
        good = tmp_path / "good.png"
        good.write_bytes(PNG_BYTES)
        assert acp_protocol._native_image_path({**call, "rawOutput": {"imagePath": str(good)}}) == ""
        native_by_meta = {"title": "Generate image", "_meta": {"agy": {"toolName": "generate_image"}}}
        assert acp_protocol._native_image_path({**native_by_meta, "rawOutput": {"imagePath": str(good)}}) == str(good)


async def _session_turn(binary: str, cwd: Path, prompt: str, **prompt_kwargs: Any) -> tuple[Any, list[Any]]:
    completes: list[Any] = []
    session = acp_protocol.ACPSession(binary, plugin_config.PluginSettings(), cwd=cwd)
    callbacks = acp_protocol.TurnCallbacks(on_tool_complete=lambda *a: completes.append(a))
    try:
        await session.open(cwd=cwd)
        await session.start_session(cwd=cwd, mcp_servers=[])
        result = await session.prompt([{"type": "text", "text": prompt}], callbacks=callbacks, **prompt_kwargs)
        await asyncio.sleep(0.3)  # let late (post-settle) updates arrive
        return result, completes
    finally:
        await session.close()


class TestOpenToolInactivityPause:
    def test_silent_command_pauses_the_inactivity_timeout(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(acp_protocol, "OPEN_TOOL_TIMEOUT_FLOOR_SECONDS", 5.0)
        fake = make_fake_agy(name="agy-silent")
        result, completes = asyncio.run(
            _session_turn(str(fake["binary"]), tmp_path, "@@silent_command 1.2", inactivity_timeout=0.4)
        )
        assert "COMMAND_DONE" in result.text
        # #9: the shell card preview is the readable output tail plus the exit code.
        assert completes and completes[0][3] == "line one line two done [exit 0]"

    def test_daemon_command_does_not_pause_and_hard_cap_still_times_out(
        self, make_fake_agy: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(acp_protocol, "OPEN_TOOL_TIMEOUT_FLOOR_SECONDS", 5.0)
        fake = make_fake_agy(name="agy-daemon")
        with pytest.raises(acp_protocol.ACPError, match="timed out after 0s"):
            asyncio.run(_session_turn(str(fake["binary"]), tmp_path, "@@silent_command 1.5 daemon",
                                      inactivity_timeout=0.4))
        monkeypatch.setattr(acp_protocol, "OPEN_TOOL_TIMEOUT_FLOOR_SECONDS", 0.8)
        with pytest.raises(acp_protocol.ACPError, match="timed out after 1s"):
            asyncio.run(_session_turn(str(fake["binary"]), tmp_path, "@@silent_command 3.0",
                                      inactivity_timeout=0.3))


@pytest.mark.live_agy
class TestLiveAgyParity:
    def test_live_session_log_check_and_throwaway_cleanup(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        """Real agy: a healthy turn passes the session-log check, and the throwaway files go."""
        import shutil
        import tempfile

        binary = shutil.which("agy")
        if not binary:
            pytest.skip("`agy` CLI is not installed on PATH")
        # Real agy uses the OS account's ~/.gemini while HERMES_HOME stays isolated.
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)
        marks: list[Any] = []
        steps: list[Any] = []
        orig_mark, orig_read = agy_session_db.mark_session_log, agy_session_db.read_last_step

        def _mark(root: Any, sid: Any) -> Any:
            marks.append(orig_mark(root, sid))
            return marks[-1]

        def _read(mark: Any) -> Any:
            steps.append(orig_read(mark))
            return steps[-1]

        monkeypatch.setattr(agy_session_db, "mark_session_log", _mark)
        monkeypatch.setattr(agy_session_db, "read_last_step", _read)

        async def _run() -> tuple[str, Path, list[Path]]:
            owned = Path(tempfile.mkdtemp(prefix="hermes-agy-live-parity-", dir="/tmp"))
            session = acp_protocol.ACPSession(binary, plugin_config.PluginSettings(), cwd=owned)
            try:
                await session.open(cwd=owned)
                await session.start_session(cwd=owned, mcp_servers=[], model="gemini-4-hydrogen")
                result = await session.prompt([{"type": "text", "text": "Reply with exactly: PARITY-OK"}])
            finally:
                await session.close()
            sid = str(session.session_id)
            root = session.agy_data_root
            files = [root / "conversations" / f"{sid}.db", root / "brain" / sid, root / "annotations" / f"{sid}.pbtxt"]
            assert files[0].is_file()  # verified layout: <gemini_dir>/antigravity-cli/conversations/<sid>.db
            assert await acp_protocol.remove_throwaway_session_files(session, owned) is True
            shutil.rmtree(owned, ignore_errors=True)
            return result.text, owned, files

        text, _owned, files = asyncio.run(_run())
        assert "PARITY-OK" in text
        assert marks and marks[0] is not None and marks[0].start_index == -1
        assert steps and steps[0] is not None and steps[0].step_type != agy_session_db.ERROR_STEP_TYPE
        assert steps[0].reached_model is True
        assert not any(p.exists() for p in files)


class TestStdoutAndPostSettle:
    def test_stray_non_json_lines_are_skipped(self, make_fake_agy: Any, tmp_path: Path) -> None:
        fake = make_fake_agy(name="agy-stray")
        result, _ = asyncio.run(_session_turn(str(fake["binary"]), tmp_path, "@@stray_stdout 5"))
        assert result.text == "STRAY_OK"

    def test_persistent_garbage_still_fails_the_stream(self, make_fake_agy: Any, tmp_path: Path) -> None:
        fake = make_fake_agy(name="agy-garbage")
        limit = acp_protocol.MAX_CONSECUTIVE_NON_JSON_LINES
        with pytest.raises(acp_protocol.ACPError, match="ACP stream failed"):
            asyncio.run(_session_turn(str(fake["binary"]), tmp_path, f"@@stray_stdout {limit + 5}"))

    def test_update_after_settle_is_logged(self, make_fake_agy: Any, tmp_path: Path,
                                           caplog: pytest.LogCaptureFixture) -> None:
        fake = make_fake_agy(name="agy-late")
        with caplog.at_level(logging.INFO, logger=acp_protocol.logger.name):
            result, _ = asyncio.run(_session_turn(str(fake["binary"]), tmp_path, "@@after_settle"))
        assert result.text == "SETTLED"
        assert any("arrived after the turn settled" in r.getMessage() for r in caplog.records)
