"""v0.4.0 Wave 2: bridged producer-tool media auto-attach and per-model thinking levels.

Media tests run the real path: fake ``agy`` -> stdio MCP shim -> loopback bridge ->
``dispatch_tool`` -> (faked) Hermes tool handler, then the client's turn completion.
Thinking tests drive ``--per-model-thinking`` fake agy sessions that mirror live agy 1.5.30.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest

import acp_protocol
import client as acp_client_mod
import config as plugin_config
import hermes_bridge_tools
import session_pool as pool_mod

PLUGIN_ROOT = Path(__file__).resolve().parent.parent

FOUR = ("low", "medium", "high", "xhigh")
THREE = ("low", "medium", "high")


def _load_plugin_init() -> Any:
    mod_name = "hermes_antigravity_acp_wave2_test_init"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, PLUGIN_ROOT / "__init__.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _producer_spec(registry_name: str) -> dict[str, Any]:
    return {
        "description": f"{registry_name} (test)",
        "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}}},
        "_dispatch": "registry",
        "registry_name": registry_name,
    }


@pytest.fixture
def media_env(
    make_fake_agy: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> dict[str, Any]:
    """Fake agy + bridge with producer tools whose Hermes handlers return canned results."""
    fake = make_fake_agy(name="agy-media")
    results: dict[str, Any] = {}
    calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_handle_function_call(name: str, args: dict[str, Any], **_kw: Any) -> str:
        calls.append((name, dict(args)))
        outcome = results[name]
        if callable(outcome):
            return outcome(args)
        return outcome

    import model_tools

    monkeypatch.setattr(model_tools, "handle_function_call", _fake_handle_function_call)
    monkeypatch.setattr(
        hermes_bridge_tools,
        "build_catalog",
        lambda settings=None, agent=None: {
            name: _producer_spec(name) for name in ("image_generate", "video_generate", "text_to_speech")
        },
    )
    media_dir = tmp_path / "media out"  # a space: JSON-field paths may legally contain one
    media_dir.mkdir()
    return {"fake": fake, "results": results, "calls": calls, "media_dir": media_dir}


def _run_turn(
    fake: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    prompt_lines: list[str],
    platform: str | None,
    session_id: str,
    history: list[dict[str, Any]] | None = None,
    pool: pool_mod.ACPSessionPool | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Run one streamed turn; return (joined deltas, final message.content, messages sent)."""
    agent = SimpleNamespace(
        session_id=session_id,
        platform=platform,
        _memory_store=None,
        _memory_manager=None,
    )
    monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent)
    own_pool = pool is None
    pool = pool or pool_mod.ACPSessionPool()
    messages = [*(history or []), {"role": "user", "content": "\n".join(prompt_lines)}]
    try:
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
        deltas: list[str] = []
        final: Any = None
        for chunk in client.chat.completions.create(
            model="gemini-4-neon",
            messages=messages,
            stream=True,
            _acp_session_id=session_id,
        ):
            if chunk.choices and chunk.choices[0].delta.content:
                deltas.append(chunk.choices[0].delta.content)
            resp = getattr(chunk, "_response", None)
            if resp is not None:
                final = resp
        assert final is not None
        return "".join(deltas), final.choices[0].message.content, messages
    finally:
        if own_pool:
            pool.shutdown_all_sync()


def _quiet(tool: str, args: dict[str, Any]) -> str:
    return f"@@call_bridge_quiet {tool} {json.dumps(args)}"


class TestProducerMediaExtraction:
    def test_image_field_priority_success_gate_and_path_shape(self) -> None:
        extract = hermes_bridge_tools.extract_produced_media
        full = {"success": True, "host_image": "/h/a.png", "image": "/i/a.png", "agent_visible_image": "/v/a.png"}
        assert extract("image_generate", json.dumps(full)) == (["/h/a.png"], False)
        assert extract("image_generate", {"success": True, "image": "/i/a.png", "agent_visible_image": "/v/a.png"}) == (
            ["/i/a.png"],
            False,
        )
        assert extract("image_generate", {"success": True, "agent_visible_image": "/v/a.webp"}) == (["/v/a.webp"], False)
        # An invalid higher-priority field falls through to the next valid one (Hermes next()).
        assert extract("image_generate", {"success": True, "host_image": "https://cdn/x.png", "image": "/i/b.png"}) == (
            ["/i/b.png"],
            False,
        )
        assert extract("image_generate", {"success": False, "image": "/i/a.png"}) == ([], False)
        assert extract("image_generate", {"image": "/i/a.png"}) == ([], False)
        assert extract("image_generate", "not json MEDIA:/i/a.png") == ([], False)
        assert extract("image_generate", {"success": True, "image": "/i/a\n.png"}) == ([], False)
        assert extract("video_generate", {"success": True, "video": "/v/clip.mp4"}) == (["/v/clip.mp4"], False)
        assert extract("web_search", {"success": True, "image": "/i/a.png"}) == ([], False)

    def test_tts_media_tags_and_voice_flag(self) -> None:
        extract = hermes_bridge_tools.extract_produced_media
        voice = json.dumps({
            "success": True,
            "file_path": "/tts/say.ogg",
            "media_tag": "[[audio_as_voice]]\nMEDIA:/tts/say.ogg",
        })
        assert extract("text_to_speech", voice) == (["/tts/say.ogg"], True)
        plain = json.dumps({"success": True, "media_tag": "MEDIA:/tts/say.mp3"})
        assert extract("text_to_speech", plain) == (["/tts/say.mp3"], False)
        # The stock JSON result's own path fields count; voice_compatible alone sets the flag.
        assert extract("text_to_speech", json.dumps({"success": True, "file_path": "/tts/say.ogg"})) == (
            ["/tts/say.ogg"],
            False,
        )
        assert extract("text_to_speech_tool", {"success": True, "file_path": "/tts/v.ogg", "voice_compatible": True}) == (
            ["/tts/v.ogg"],
            True,
        )
        # A non-JSON text result still uses the extension-anchored MEDIA: tags.
        assert extract("text_to_speech", "[[audio_as_voice]]\nMEDIA:/tts/text.ogg") == (["/tts/text.ogg"], True)

    def test_tts_multi_chunk_json_result(self) -> None:
        a, b = "/tmp/hermes-tts/part1.ogg", "/tmp/hermes-tts/part2.ogg"
        raw = json.dumps({
            "success": True,
            "file_path": a,
            "file_paths": [a, b],
            "media_tag": f"[[audio_as_voice]]\nMEDIA:{a}\nMEDIA:{b}",
            "provider": "edge",
            "voice_compatible": True,
        })
        assert hermes_bridge_tools.extract_produced_media("text_to_speech", raw) == ([a, b], True)
        # media_tag alone (no path fields) splits on its real newlines too.
        tag_only = json.dumps({"success": True, "media_tag": f"MEDIA:{a}\nMEDIA:{b}"})
        assert hermes_bridge_tools.extract_produced_media("text_to_speech", tag_only) == ([a, b], False)

    def test_tts_windows_and_spaced_paths_survive_intact(self) -> None:
        extract = hermes_bridge_tools.extract_produced_media
        # ``\n`` here is a literal backslash + "n" inside a Windows path, never a line break.
        win = "C:\\Users\\nobody\\AppData\\Local\\Temp\\tts.ogg"
        raw_win = json.dumps({
            "success": True,
            "file_path": win,
            "file_paths": [win],
            "media_tag": f"[[audio_as_voice]]\nMEDIA:{win}",
            "voice_compatible": True,
        })
        assert extract("text_to_speech", raw_win) == ([win], True)
        spaced = "/Users/Jane Doe/audio.ogg"
        raw_spaced = json.dumps({
            "success": True,
            "file_path": spaced,
            "media_tag": f"MEDIA:{spaced}",
            "voice_compatible": False,
        })
        assert extract("text_to_speech", raw_spaced) == ([spaced], False)

    def test_tts_failed_json_yields_nothing(self) -> None:
        extract = hermes_bridge_tools.extract_produced_media
        assert extract("text_to_speech", json.dumps({"success": False})) == ([], False)
        assert extract("text_to_speech", json.dumps({
            "success": False,
            "error": "provider down",
            "file_path": "/tts/stale.ogg",
            "media_tag": "[[audio_as_voice]]\nMEDIA:/tts/stale.ogg",
        })) == ([], False)
        assert extract("text_to_speech", {"error": "no success key", "file_path": "/tts/x.ogg"}) == ([], False)

    @pytest.mark.parametrize(
        "text",
        [
            "Sent. MEDIA: /tmp/a.png",
            'MEDIA:"/tmp/my file.png"',
            "See MEDIA:`/tmp/a.png`",
            "Here it is: MEDIA:/tmp/my file.png.",
            "**MEDIA:/tmp/my file.png**",
        ],
    )
    def test_spaced_quoted_and_emphasized_media_tags_are_not_duplicated(self, text: str) -> None:
        path = "/tmp/my file.png" if "my file" in text else "/tmp/a.png"
        assert hermes_bridge_tools.build_turn_media_suffix([(path, False)], text, platform="discord") == ""

    def test_longer_path_with_same_prefix_is_not_a_reference(self) -> None:
        suffix = hermes_bridge_tools.build_turn_media_suffix([("/tmp/a.png", False)], "MEDIA:/tmp/a.png.bak")
        assert suffix == "\nMEDIA:/tmp/a.png"

    def test_desktop_suffix_omits_voice_directive(self) -> None:
        build = hermes_bridge_tools.build_turn_media_suffix
        entries = [("/tts/a.ogg", True)]
        assert build(entries, "Hi", platform="desktop") == "\nMEDIA:/tts/a.ogg"
        assert build(entries, "Hi", platform="discord") == "\n[[audio_as_voice]]\nMEDIA:/tts/a.ogg"

    def test_constants_match_live_hermes_collector(self) -> None:
        run_media_append = pytest.importorskip("gateway.run_media_append")
        assert hermes_bridge_tools.JSON_MEDIA_TOOL_PATH_FIELDS == run_media_append._JSON_MEDIA_TOOL_PATH_FIELDS
        assert hermes_bridge_tools.AUTO_APPEND_MEDIA_TOOL_NAMES == frozenset(
            run_media_append._AUTO_APPEND_MEDIA_TOOL_NAMES
        )
        assert hermes_bridge_tools._TOOL_MEDIA_RE.pattern == run_media_append._TOOL_MEDIA_RE.pattern
        assert hermes_bridge_tools._JSON_MEDIA_PATH_RE.pattern == run_media_append._JSON_MEDIA_PATH_RE.pattern


class TestBridgedMediaAutoAttach:
    def test_image_generate_appends_host_image_on_discord_stream_matches_final(
        self,
        media_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        host = str(media_env["media_dir"] / "cat.png")
        media_env["results"]["image_generate"] = json.dumps({
            "success": True,
            "host_image": host,
            "image": "/workspace/cat.png",
            "agent_visible_image": "/workspace/cat.png",
        })
        streamed, final, _ = _run_turn(
            media_env["fake"],
            monkeypatch,
            prompt_lines=[_quiet("image_generate", {"prompt": "a cat"})],
            platform="discord",
            session_id="media-img",
        )
        assert final == f"Here you go.\nMEDIA:{host}"
        assert streamed == final
        assert media_env["calls"] == [("image_generate", {"prompt": "a cat"})]

    def test_video_and_voice_tts_in_one_turn_on_desktop(
        self,
        media_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        video = str(media_env["media_dir"] / "clip.mp4")
        ogg = "/tmp/hermes-tts/reply.ogg"
        media_env["results"]["video_generate"] = json.dumps({"success": True, "video": video})
        media_env["results"]["text_to_speech"] = json.dumps({
            "success": True,
            "file_path": ogg,
            "media_tag": f"[[audio_as_voice]]\nMEDIA:{ogg}",
        })
        streamed, final, _ = _run_turn(
            media_env["fake"],
            monkeypatch,
            prompt_lines=[
                _quiet("video_generate", {"prompt": "waves"}),
                _quiet("text_to_speech", {"text": "hello"}),
            ],
            platform="desktop",
            session_id="media-vid-tts",
        )
        # Desktop renders MEDIA: lines as cards but would print [[audio_as_voice]] literally.
        assert final == f"Here you go.\nMEDIA:{video}\nMEDIA:{ogg}"
        assert streamed == final

    def test_multi_chunk_spaced_voice_tts_on_discord_gets_voice_directive(
        self,
        media_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        part1 = str(media_env["media_dir"] / "reply 1.ogg")
        part2 = str(media_env["media_dir"] / "reply 2.ogg")
        media_env["results"]["text_to_speech"] = json.dumps({
            "success": True,
            "file_path": part1,
            "file_paths": [part1, part2],
            "media_tag": f"[[audio_as_voice]]\nMEDIA:{part1}\nMEDIA:{part2}",
            "voice_compatible": True,
        })
        streamed, final, _ = _run_turn(
            media_env["fake"],
            monkeypatch,
            prompt_lines=[_quiet("text_to_speech", {"text": "hello"})],
            platform="discord",
            session_id="media-tts-discord",
        )
        assert final == f"Here you go.\n[[audio_as_voice]]\nMEDIA:{part1}\nMEDIA:{part2}"
        assert streamed == final

    def test_dedup_against_model_text_and_repeated_results(
        self,
        media_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        img = str(media_env["media_dir"] / "same.png")
        ogg = "/tmp/hermes-tts/said.ogg"
        media_env["results"]["image_generate"] = json.dumps({"success": True, "image": img})
        media_env["results"]["text_to_speech"] = json.dumps({
            "success": True,
            "media_tag": f"[[audio_as_voice]]\nMEDIA:{ogg}",
        })
        # The model already delivered the image; the same image was produced twice.
        streamed, final, _ = _run_turn(
            media_env["fake"],
            monkeypatch,
            prompt_lines=[
                _quiet("image_generate", {"prompt": "one"}),
                _quiet("image_generate", {"prompt": "two"}),
                _quiet("text_to_speech", {"text": "hi"}),
                f"@@reply Done:\\nMEDIA:{img}",
            ],
            platform="telegram",
            session_id="media-dedup",
        )
        assert final == f"Done:\nMEDIA:{img}\n[[audio_as_voice]]\nMEDIA:{ogg}"
        assert final.count(f"MEDIA:{img}") == 1
        assert streamed == final

        # Everything already delivered -> nothing appended at all.
        streamed2, final2, _ = _run_turn(
            media_env["fake"],
            monkeypatch,
            prompt_lines=[
                _quiet("image_generate", {"prompt": "again"}),
                f"@@reply MEDIA:{img}",
            ],
            platform="telegram",
            session_id="media-dedup-2",
        )
        assert final2 == f"MEDIA:{img}"
        assert streamed2 == final2

    @pytest.mark.parametrize("platform", ["cli", "tui", None, "", "api_server", "acp", "subagent", "batch"])
    def test_no_append_on_non_rendering_surfaces(
        self,
        media_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        platform: str | None,
    ) -> None:
        media_env["results"]["image_generate"] = json.dumps({
            "success": True,
            "image": str(media_env["media_dir"] / "cli.png"),
        })
        streamed, final, _ = _run_turn(
            media_env["fake"],
            monkeypatch,
            prompt_lines=[_quiet("image_generate", {"prompt": "x"})],
            platform=platform,
            session_id=f"media-term-{platform}",
        )
        assert final == "Here you go."
        assert streamed == final
        assert media_env["calls"]

    def test_no_append_on_failed_or_raising_tool(
        self,
        media_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bad = str(media_env["media_dir"] / "bad.png")
        media_env["results"]["image_generate"] = json.dumps({
            "success": False,
            "error": "quota exhausted",
            "image": bad,
        })

        def _boom(_args: dict[str, Any]) -> str:
            raise RuntimeError("tts backend down")

        media_env["results"]["text_to_speech"] = _boom
        streamed, final, _ = _run_turn(
            media_env["fake"],
            monkeypatch,
            prompt_lines=[
                _quiet("image_generate", {"prompt": "x"}),
                _quiet("text_to_speech", {"text": "x"}),
            ],
            platform="discord",
            session_id="media-fail",
        )
        assert final == "Here you go."
        assert streamed == final
        assert len(media_env["calls"]) == 2

    def test_no_append_on_interrupted_turn(
        self,
        media_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        holder: dict[str, Any] = {}
        img = str(media_env["media_dir"] / "late.png")

        def _produce_then_interrupt(_args: dict[str, Any]) -> str:
            holder["agent"]._interrupt_requested = True
            return json.dumps({"success": True, "image": img})

        media_env["results"]["image_generate"] = _produce_then_interrupt
        agent = SimpleNamespace(
            session_id="media-int",
            platform="discord",
            _memory_store=None,
            _memory_manager=None,
            _interrupt_requested=False,
        )
        holder["agent"] = agent
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent)
        pool = pool_mod.ACPSessionPool()
        deltas: list[str] = []
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(media_env["fake"]["binary"]), pool=pool)
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": _quiet("image_generate", {"prompt": "x"})}],
                stream=True,
                _acp_session_id="media-int",
            )
            with pytest.raises(InterruptedError):
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        deltas.append(chunk.choices[0].delta.content)
        finally:
            pool.shutdown_all_sync()
        assert media_env["calls"]
        assert "MEDIA:" not in "".join(deltas)

    def test_media_suffix_is_part_of_committed_transcript(
        self,
        media_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Hermes stores the reply with its MEDIA: suffix; the next turn must reuse the agy session."""
        img = str(media_env["media_dir"] / "keep.png")
        media_env["results"]["image_generate"] = json.dumps({"success": True, "image": img})
        pool = pool_mod.ACPSessionPool()
        try:
            _, final1, sent1 = _run_turn(
                media_env["fake"],
                monkeypatch,
                prompt_lines=[_quiet("image_generate", {"prompt": "x"})],
                platform="discord",
                session_id="media-commit",
                pool=pool,
            )
            assert final1.endswith(f"MEDIA:{img}")
            _, final2, _ = _run_turn(
                media_env["fake"],
                monkeypatch,
                prompt_lines=["plain follow-up"],
                platform="discord",
                session_id="media-commit",
                history=[*sent1, {"role": "assistant", "content": final1}],
                pool=pool,
            )
            assert final2
        finally:
            pool.shutdown_all_sync()
        log = media_env["fake"]["read_log"]()
        assert len([m for m in log if m.get("method") == "session/new"]) == 1
        prompts = [m for m in log if m.get("method") == "session/prompt"]
        assert len(prompts) == 2
        second = " ".join(b.get("text", "") for b in prompts[1]["params"]["prompt"])
        assert "<prior_conversation_context>" not in second


class TestPerModelThinkingLevels:
    def test_setup_reasoning_efforts_per_family_aliases_and_observed_override(self) -> None:
        plugin = _load_plugin_init()
        setup = plugin._setup_reasoning_efforts
        for model in ("gemini-4-neon", "gemini-4-hydrogen", "neon", "hydrogen", "neon-xhigh", "NEON"):
            assert setup(model) == FOUR, model
        for model in ("gemini-4-carbon", "claude-opus-5-5", "claude-sonnet-5-5", "opus", "sonnet", "carbon-high"):
            assert setup(model) == THREE, model
        for model in ("gemini-pro-orchestrator-neon", "gemini-pro-orchestrator", "gemini-pro-orchestrator-argon"):
            assert setup(model) == (), model
        assert setup("antigravity-acp/claude-opus-5-5") == THREE
        assert setup("gemini-9-future") == plugin_config.REASONING_EFFORTS
        assert setup(None) == plugin_config.REASONING_EFFORTS
        assert all("none" not in setup(m) for m in ("gemini-4-neon", "claude-opus-5-5", "gemini-9-future"))
        assert plugin.profile.supported_reasoning_efforts("opus") == THREE

        # A live session's advertised levels override the static table until invalidation.
        # (The spec-loaded plugin is a package with its own ``config`` module instance.)
        plugin._config.record_observed_thinking_levels("gemini-4-carbon", ["low", "medium", "high", "xhigh"])
        plugin._config.record_observed_thinking_levels("gemini-9-future", [])
        assert setup("carbon") == FOUR
        assert setup("gemini-9-future") == ()
        plugin.profile.invalidate_catalog_cache()
        assert setup("carbon") == THREE
        assert setup("gemini-9-future") == plugin_config.REASONING_EFFORTS

    def test_extract_requested_thinking_distinguishes_disabled_from_unspecified(self) -> None:
        extract = acp_client_mod._extract_requested_thinking
        disabled = acp_client_mod.THINKING_DISABLED
        assert extract({"_acp_reasoning_config": {"enabled": False}}, "high") == disabled
        assert extract({"_acp_reasoning_config": {"enabled": True, "effort": "none"}}, "") == disabled
        assert extract({"extra_body": {"reasoning": {"effort": "off"}}}, "") == disabled
        assert extract({"reasoning_effort": "none"}, "") == disabled
        assert extract({}, "") is None
        assert extract({}, "high") == "high"
        assert extract({"_acp_reasoning_config": {"effort": "max"}}, "") == "xhigh"


def _thought_sets(log: list[dict[str, Any]]) -> list[str]:
    return [
        m["params"]["value"]
        for m in log
        if m.get("method") == "session/set_config_option" and m["params"].get("configId") == "thought_level"
    ]


class TestThinkingAppliedToSession:
    def _turn(
        self,
        client: Any,
        model: str,
        sid: str,
        history: list[dict[str, Any]],
        text: str,
        **extra: Any,
    ) -> list[dict[str, Any]]:
        user = {"role": "user", "content": text}
        resp = client.chat.completions.create(
            model=model,
            messages=[*history, user],
            stream=False,
            _acp_session_id=sid,
            **extra,
        )
        return [*history, user, {"role": "assistant", "content": resp.choices[0].message.content}]

    def _setup(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        sid: str,
    ) -> tuple[dict[str, Any], Any, pool_mod.ACPSessionPool]:
        fake = make_fake_agy(name=f"agy-{sid}", extra_flags=["--per-model-thinking"])
        agent = SimpleNamespace(session_id=sid, platform="cli", _memory_store=None, _memory_manager=None)
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent)
        pool = pool_mod.ACPSessionPool()
        return fake, acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool), pool

    @pytest.mark.parametrize(
        "disable_kwargs",
        [
            {"_acp_reasoning_config": {"enabled": False}},
            {"_acp_reasoning_config": {"enabled": True, "effort": "none"}},
            {"reasoning_effort": "none"},
        ],
        ids=["enabled-false", "effort-none", "top-level-none"],
    )
    def test_reasoning_none_drops_xhigh_session_to_low_and_unspecified_keeps_it(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        disable_kwargs: dict[str, Any],
    ) -> None:
        fake, client, pool = self._setup(make_fake_agy, monkeypatch, "think-none")
        try:
            hist = self._turn(client, "gemini-4-neon", "think-none", [], "one",
                              _acp_reasoning_config={"enabled": True, "effort": "xhigh"})
            assert _thought_sets(fake["read_log"]()) == ["xhigh"]
            hist = self._turn(client, "gemini-4-neon", "think-none", hist, "two", **disable_kwargs)
            assert _thought_sets(fake["read_log"]()) == ["xhigh", "low"]
            # Omitted reasoning leaves the live level alone (no RPC, still low).
            self._turn(client, "gemini-4-neon", "think-none", hist, "three")
            assert _thought_sets(fake["read_log"]()) == ["xhigh", "low"]
            (pooled,) = list(pool._sessions.values())
            assert pooled.acp.selected_thinking == "low"
        finally:
            pool.shutdown_all_sync()

    def test_unspecified_reasoning_never_forces_low(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake, client, pool = self._setup(make_fake_agy, monkeypatch, "think-unspec")
        try:
            self._turn(client, "gemini-4-neon", "think-unspec", [], "one")
            assert _thought_sets(fake["read_log"]()) == []
            (pooled,) = list(pool._sessions.values())
            assert pooled.acp.selected_thinking == "high"
        finally:
            pool.shutdown_all_sync()

    def test_xhigh_on_opus_clamps_to_high_and_none_goes_low(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake, client, pool = self._setup(make_fake_agy, monkeypatch, "think-opus")
        try:
            hist = self._turn(client, "claude-opus-5-5", "think-opus", [], "one",
                              _acp_reasoning_config={"enabled": True, "effort": "xhigh"})
            assert _thought_sets(fake["read_log"]()) == ["high"]
            assert plugin_config.get_observed_thinking_levels("claude-opus-5-5") == THREE
            self._turn(client, "claude-opus-5-5", "think-opus", hist, "two",
                       _acp_reasoning_config={"enabled": False})
            assert _thought_sets(fake["read_log"]()) == ["high", "low"]
        finally:
            pool.shutdown_all_sync()

    def test_orchestrator_makes_no_thought_level_calls(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake, client, pool = self._setup(make_fake_agy, monkeypatch, "think-orch")
        try:
            hist = self._turn(client, "gemini-pro-orchestrator-neon", "think-orch", [], "one",
                              _acp_reasoning_config={"enabled": True, "effort": "xhigh"})
            self._turn(client, "gemini-pro-orchestrator-neon", "think-orch", hist, "two",
                       _acp_reasoning_config={"enabled": False})
            log = fake["read_log"]()
            assert _thought_sets(log) == []
            model_sets = [
                m["params"]["value"]
                for m in log
                if m.get("method") == "session/set_config_option" and m["params"].get("configId") == "model"
            ]
            assert model_sets == ["gemini-pro-orchestrator-neon"]
            assert plugin_config.get_observed_thinking_levels("gemini-pro-orchestrator-neon") == ()
        finally:
            pool.shutdown_all_sync()

    def test_aux_turn_clamps_against_known_model_levels(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake, client, pool = self._setup(make_fake_agy, monkeypatch, "think-aux")
        real_load = plugin_config.load_settings

        def _aux_allowed(*a: Any, **kw: Any) -> plugin_config.PluginSettings:
            from dataclasses import replace

            return replace(real_load(*a, **kw), allow_aux_calls=True)

        monkeypatch.setattr(plugin_config, "load_settings", _aux_allowed)
        try:
            # Each aux turn is a fresh agy process that rewrites the log: read it per turn.
            for reasoning, expected in (({"enabled": True, "effort": "xhigh"}, ["high"]), ({"enabled": False}, ["low"])):
                client.chat.completions.create(
                    model="claude-opus-5-5",
                    messages=[{"role": "user", "content": "aux"}],
                    stream=False,
                    _acp_is_aux=True,
                    _acp_reasoning_config=reasoning,
                )
                assert _thought_sets(fake["read_log"]()) == expected
        finally:
            pool.shutdown_all_sync()


def _current(acp: acp_protocol.ACPSession, category: str) -> str | None:
    opt = acp._find_config_option(category)
    return None if opt is None else opt.get("currentValue")


class TestEffortSuffixedModelSwitch:
    """``set_model("<model>-<effort>")`` across models whose thinking tiers differ."""

    def _switch(self, make_fake_agy: Any, start: str, target: str, thinking: str | None = None) -> dict[str, Any]:
        fake = make_fake_agy(name="agy-switch", extra_flags=["--per-model-thinking"])
        pool = pool_mod.ACPSessionPool()

        async def _go() -> dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="agy-switch-") as tmp:
                acp = acp_protocol.ACPSession(str(fake["binary"]), plugin_config.PluginSettings(), cwd=tmp)
                try:
                    await acp.open(cwd=tmp, timeout=30)
                    await acp.start_session(cwd=tmp, mcp_servers=[], model=start, timeout=30)
                    await acp.set_model(target, thinking)
                    return {"model": _current(acp, "model"), "thinking": _current(acp, "thought_level")}
                finally:
                    await acp.close()

        try:
            return pool.run_sync(_go(), timeout=60)
        finally:
            pool.shutdown_all_sync()

    def test_orchestrator_to_opus_high(self, make_fake_agy: Any) -> None:
        seen = self._switch(make_fake_agy, "gemini-pro-orchestrator-neon", "claude-opus-5-5-high")
        assert seen == {"model": "claude-opus-5-5", "thinking": "high"}

    def test_opus_to_neon_xhigh(self, make_fake_agy: Any) -> None:
        seen = self._switch(make_fake_agy, "claude-opus-5-5", "gemini-4-neon-xhigh")
        assert seen == {"model": "gemini-4-neon", "thinking": "xhigh"}

    def test_neon_to_opus_xhigh_clamps_to_high(self, make_fake_agy: Any) -> None:
        seen = self._switch(make_fake_agy, "gemini-4-neon", "claude-opus-5-5-xhigh")
        assert seen == {"model": "claude-opus-5-5", "thinking": "high"}

    def test_switch_to_orchestrator_with_thinking_skips_thought_level(self, make_fake_agy: Any) -> None:
        seen = self._switch(make_fake_agy, "gemini-4-neon", "gemini-pro-orchestrator-neon", "high")
        assert seen == {"model": "gemini-pro-orchestrator-neon", "thinking": None}


class TestAuxTurnClampsAgainstLiveSession:
    @pytest.mark.parametrize(
        ("default_model", "reasoning", "expected"),
        [
            ("claude-opus-5-5", {"enabled": True, "effort": "xhigh"}, ["high"]),
            ("gemini-pro-orchestrator-neon", {"enabled": False}, []),
        ],
        ids=["xhigh-on-3-level-default", "disabled-on-orchestrator-default"],
    )
    def test_aux_turn_without_model_uses_live_levels(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        default_model: str,
        reasoning: dict[str, Any],
        expected: list[str],
    ) -> None:
        fake = make_fake_agy(
            name="agy-aux-default",
            extra_flags=["--per-model-thinking", f"--default-model={default_model}"],
        )
        agent = SimpleNamespace(session_id="aux-default", platform="cli", _memory_store=None, _memory_manager=None)
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent)
        real_load = plugin_config.load_settings

        def _aux_allowed(*a: Any, **kw: Any) -> plugin_config.PluginSettings:
            from dataclasses import replace

            return replace(real_load(*a, **kw), allow_aux_calls=True, aux_model="", default_model="")

        monkeypatch.setattr(plugin_config, "load_settings", _aux_allowed)
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            resp = client.chat.completions.create(
                model="",  # effective_model=None: agy's account default model answers.
                messages=[{"role": "user", "content": "aux"}],
                stream=False,
                _acp_is_aux=True,
                _acp_reasoning_config=reasoning,
            )
            assert resp.choices[0].message.content
        finally:
            pool.shutdown_all_sync()
        log = fake["read_log"]()
        assert _thought_sets(log) == expected
        assert not [
            m for m in log
            if m.get("method") == "session/set_config_option" and m["params"].get("configId") == "model"
        ]


@pytest.mark.live_agy
class TestLiveAgyPerModelThinking:
    def test_live_agy_thought_levels_per_model_and_switch_down_to_low(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Zero inference: initialize + session/new + set_config_option only (no prompt)."""
        binary = shutil.which("agy")
        if not binary:
            pytest.skip("`agy` CLI is not installed on PATH")
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)
        pool = pool_mod.ACPSessionPool()

        async def _probe() -> dict[str, Any]:
            seen: dict[str, Any] = {}
            with tempfile.TemporaryDirectory(prefix="agy-live-think-") as tmp:
                acp = acp_protocol.ACPSession(binary, plugin_config.PluginSettings(), cwd=tmp)
                try:
                    await acp.open(cwd=tmp, timeout=30)
                    seen["version"] = str(acp.agent_info.get("version") or "")
                    await acp.start_session(cwd=tmp, mcp_servers=[], timeout=30)

                    async def _apply(requested: str | None) -> str | None:
                        level = acp_client_mod._clamp_thinking_for_session(acp, requested)
                        if level:
                            await acp.set_model(None, level)
                        return level

                    await acp.set_model("gemini-4-neon")
                    seen["neon_up"] = await _apply("xhigh")
                    seen["neon_up_now"] = acp.selected_thinking
                    seen["neon_down"] = await _apply(acp_client_mod.THINKING_DISABLED)
                    seen["neon_down_now"] = acp.selected_thinking

                    await acp.set_model("claude-opus-5-5")
                    seen["opus_up"] = await _apply("xhigh")
                    seen["opus_down"] = await _apply(acp_client_mod.THINKING_DISABLED)
                    seen["opus_down_now"] = acp.selected_thinking

                    await acp.set_model("gemini-pro-orchestrator-neon")
                    seen["orch"] = await _apply(acp_client_mod.THINKING_DISABLED)
                finally:
                    await acp.close()
            return seen

        try:
            seen = pool.run_sync(_probe(), timeout=120)
        finally:
            pool.shutdown_all_sync()

        assert seen["version"]
        assert (seen["neon_up"], seen["neon_up_now"]) == ("xhigh", "xhigh")
        assert (seen["neon_down"], seen["neon_down_now"]) == ("low", "low")
        assert seen["opus_up"] == "high"
        assert (seen["opus_down"], seen["opus_down_now"]) == ("low", "low")
        assert seen["orch"] is None
        # Observed live configOptions now drive the setup picker.
        assert plugin_config.get_observed_thinking_levels("gemini-4-neon") == FOUR
        assert plugin_config.get_observed_thinking_levels("claude-opus-5-5") == THREE
        assert plugin_config.get_observed_thinking_levels("gemini-pro-orchestrator-neon") == ()
        assert plugin_config.thinking_levels_for_model("opus") == THREE
        assert plugin_config.thinking_levels_for_model("gemini-pro-orchestrator-neon") == ()
