"""Tests for plugin.yaml Manifest v2, PluginSettings, binary/workspace discovery, and env hygiene."""
from __future__ import annotations

import os
from pathlib import Path
import stat

import pytest

import config as plugin_config
import process_supervisor

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class TestManifestV2:
    def test_plugin_yaml_parses_and_validates_with_stock_hermes(self) -> None:
        from hermes_cli.plugins_manifest import (
            SUPPORTED_MANIFEST_VERSION,
            parse_manifest_file,
            validate_config_schema,
        )

        manifest_file = PLUGIN_ROOT / "plugin.yaml"
        manifest = parse_manifest_file(
            manifest_file,
            PLUGIN_ROOT,
            source="user",
            prefix="antigravity-acp",
        )
        assert manifest is not None
        assert manifest.name == "antigravity-acp"
        assert manifest.kind == "model-provider"
        assert manifest.manifest_version == SUPPORTED_MANIFEST_VERSION == 2
        assert manifest.version == "0.3.0"
        assert manifest.requires_hermes == ">=1.0.0"

        import mcp_stdio_shim

        assert plugin_config.PLUGIN_VERSION == "0.3.0"
        assert mcp_stdio_shim.SHIM_VERSION == "0.3.0"

        defaults = {
            key: spec.get("default")
            for key, spec in manifest.config_schema.items()
            if isinstance(spec, dict)
        }
        assert defaults["allow_aux_calls"] is False
        assert validate_config_schema("antigravity-acp", manifest.config_schema, defaults) == []

        errors = validate_config_schema(
            "antigravity-acp",
            manifest.config_schema,
            {
                "auto_approve_mcp": "not-a-bool",
                "hermes_tools": "not-a-list",
                "max_concurrent_sessions": "not-an-int",
            },
        )
        assert len(errors) >= 3


class TestPluginSettings:
    def test_defaults_and_non_mapping_handling(self) -> None:
        default_from_none = plugin_config.parse_settings(None)
        default_from_list = plugin_config.parse_settings(["bad"])  # type: ignore[arg-type]
        assert default_from_none == plugin_config.PluginSettings()
        assert default_from_list == plugin_config.PluginSettings()
        assert default_from_none.default_mode == "default"
        assert default_from_none.bridge_all_hermes_mcp is True
        assert default_from_none.auto_approve_mcp is True
        assert default_from_none.ask_tools == plugin_config.DEFAULT_ASK_TOOLS
        assert default_from_none.ask_tools == (
            "computer_use",
            "browser_vault",
            "manage_catalog",
            "discord_admin",
        )
        assert default_from_none.max_concurrent_sessions == 4
        assert default_from_none.allow_aux_calls is False
        assert default_from_none.persist_sessions is True
        assert default_from_none.share_hermes_attachment_dirs is True

    def test_default_hermes_tools_parity_and_single_source_of_truth(self) -> None:
        import hermes_bridge_tools

        assert hermes_bridge_tools.BRIDGE_SERVER_NAME is plugin_config.BRIDGE_SERVER_NAME
        assert hermes_bridge_tools.NEVER_BRIDGED is plugin_config.NEVER_BRIDGED
        assert hermes_bridge_tools.DEFAULT_HERMES_TOOLS is plugin_config.DEFAULT_HERMES_TOOLS
        assert hermes_bridge_tools.DEFAULT_ASK_TOOLS is plugin_config.DEFAULT_ASK_TOOLS

        expected_additions = {
            "browser_cdp",
            "browser_dialog",
            "clarify",
            "todo_list",
            "video_generate",
            "video_analyze",
            "discord",
            "discord_admin",
            "manage_connections",
            "desktop_preview",
            "drive_preview",
            "annotate_preview",
            "desktop_project",
            "react_to_message",
            "focus_pane",
            "set_theme",
        }
        defaults = set(plugin_config.DEFAULT_HERMES_TOOLS)
        assert expected_additions <= defaults
        assert defaults.isdisjoint(plugin_config.NEVER_BRIDGED)
        assert defaults.isdisjoint({"send_message", "session_command", "mixture_of_agents"})

    def test_clamping_choices_and_type_validation(self) -> None:
        parsed = plugin_config.parse_settings({
            "binary": "  /opt/bin/agy  ",
            "default_model": " gemini-4-neon ",
            "default_thinking": "HIGH",
            "default_mode": "Accept-Edits",
            "include_default_customizations": True,
            "max_concurrent_sessions": 999,
            "session_idle_ttl_seconds": 5,
            "turn_inactivity_timeout_seconds": 999_999,
            "hermes_tools": ["memory", "terminal", "memory", "", 123, "web_search"],
            "bridge_all_hermes_mcp": False,
            "bridged_mcp_servers": ["github", "github", "  linear  "],
            "extra_mcp_servers": [
                {"name": "docs", "command": "npx", "args": ["-y", "docs-mcp"]},
                "local-srv",
                42,
            ],
            "ask_tools": ["browser_vault", "custom_ask"],
            "allow_aux_calls": True,
            "persist_sessions": False,
            "share_hermes_attachment_dirs": False,
        })
        assert parsed.binary == "/opt/bin/agy"
        assert parsed.default_model == "gemini-4-neon"
        assert parsed.default_thinking == "high"
        assert parsed.default_mode == "accept-edits"
        assert parsed.include_default_customizations is True
        assert parsed.max_concurrent_sessions == 64
        assert parsed.session_idle_ttl_seconds == 30
        assert parsed.turn_inactivity_timeout_seconds == 86400
        assert parsed.hermes_tools == ("memory", "terminal", "web_search")
        assert parsed.resolved_hermes_tools() == ("memory", "web_search")
        assert parsed.bridge_all_hermes_mcp is False
        assert parsed.bridged_mcp_servers == ("github", "linear")
        assert parsed.extra_mcp_servers == (
            {"name": "docs", "command": "npx", "args": ["-y", "docs-mcp"]},
            "local-srv",
        )
        assert parsed.ask_tools == ("browser_vault", "custom_ask")
        assert parsed.allow_aux_calls is True
        assert parsed.persist_sessions is False
        assert parsed.share_hermes_attachment_dirs is False

    def test_invalid_choices_and_bool_as_int_rejected(self) -> None:
        parsed = plugin_config.parse_settings({
            "default_thinking": "ludicrous",
            "default_mode": "super-auto",
            "max_concurrent_sessions": True,
            "session_idle_ttl_seconds": 0,
            "auto_approve_mcp": "yes",
            "bridge_all_hermes_mcp": "no",
            "persist_sessions": "no",
            "share_hermes_attachment_dirs": "no",
        })
        assert parsed.default_thinking == ""
        assert parsed.default_mode == "default"
        assert parsed.max_concurrent_sessions == 4
        assert parsed.session_idle_ttl_seconds == 30
        assert parsed.auto_approve_mcp is True
        assert parsed.bridge_all_hermes_mcp is True
        assert parsed.persist_sessions is True
        assert parsed.share_hermes_attachment_dirs is True

    def test_load_settings_from_profile_config_yaml(self, isolated_hermes_env: dict[str, Path]) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        (hermes_home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    antigravity-acp:\n"
            "      settings:\n"
            "        default_model: gemini-4-hydrogen\n"
            "        default_thinking: xhigh\n"
            "        max_concurrent_sessions: 2\n"
            "        allow_aux_calls: false\n",
            encoding="utf-8",
        )
        loaded = plugin_config.load_settings(hermes_home)
        assert loaded.default_model == "gemini-4-hydrogen"
        assert loaded.default_thinking == "xhigh"
        assert loaded.max_concurrent_sessions == 2
        assert loaded.allow_aux_calls is False


class TestBinaryAndWorkspaceDiscovery:
    def test_binary_resolution_priority_and_symlink_preservation(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        override_bin = _make_executable(tmp_path / "override" / "agy")
        env_primary = _make_executable(tmp_path / "env1" / "agy")
        env_secondary = _make_executable(tmp_path / "env2" / "agy")
        settings_bin = _make_executable(tmp_path / "settings" / "agy")
        path_dir = tmp_path / "pathbin"
        path_bin = _make_executable(path_dir / "agy")

        monkeypatch.setenv("PATH", str(path_dir))
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(env_primary))
        monkeypatch.setenv("AGY_COMMAND", str(env_secondary))
        settings = plugin_config.PluginSettings(binary=str(settings_bin))

        # 1. HERMES_ANTIGRAVITY_ACP_COMMAND wins over AGY_COMMAND, command_override, and settings.binary
        assert plugin_config.resolve_agy_binary(settings, command_override=str(override_bin)) == str(env_primary)
        assert plugin_config.resolve_agy_binary(settings) == str(env_primary)
        # 2. AGY_COMMAND wins over command_override and settings.binary
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_COMMAND")
        assert plugin_config.resolve_agy_binary(settings, command_override=str(override_bin)) == str(env_secondary)
        assert plugin_config.resolve_agy_binary(settings) == str(env_secondary)
        # 3. Explicit non-default command_override wins over settings.binary; bare "agy" defers to settings.binary
        monkeypatch.delenv("AGY_COMMAND")
        assert plugin_config.resolve_agy_binary(settings, command_override=str(override_bin)) == str(override_bin)
        assert plugin_config.resolve_agy_binary(settings, command_override="agy") == str(settings_bin)
        # 4. settings.binary wins over PATH
        assert plugin_config.resolve_agy_binary(settings) == str(settings_bin)
        # 5. PATH wins over mise/local fallback
        assert plugin_config.resolve_agy_binary(plugin_config.PluginSettings()) == str(path_bin)

        # 6. Symlink name preserved (e.g. mise shim)
        target = _make_executable(tmp_path / "real-mise")
        shim = Path(os.environ["HOME"]) / ".local" / "share" / "mise" / "shims" / "agy"
        shim.parent.mkdir(parents=True, exist_ok=True)
        shim.symlink_to(target)
        monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
        assert plugin_config.resolve_agy_binary(plugin_config.PluginSettings()) == str(shim)

        # Non-executable explicit file is rejected
        non_exec = tmp_path / "not-exec-agy"
        non_exec.write_text("hello", encoding="utf-8")
        non_exec.chmod(0o644)
        assert plugin_config.resolve_agy_binary(command_override=str(non_exec)) is None

    def test_bare_command_name_never_shadowed_by_cwd_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cwd_dir = tmp_path / "untrusted-repo"
        cwd_agy = _make_executable(cwd_dir / "agy")
        path_dir = tmp_path / "trusted-path"
        path_agy = _make_executable(path_dir / "agy")

        monkeypatch.chdir(cwd_dir)
        monkeypatch.setenv("PATH", str(path_dir))

        # Bare "agy" in settings.binary or command_override MUST resolve via PATH, never ./agy in CWD
        assert plugin_config.resolve_agy_binary(plugin_config.PluginSettings(binary="agy")) == str(path_agy)
        assert plugin_config.resolve_agy_binary(command_override="agy") == str(path_agy)

        # Explicit relative path "./agy" with path separator resolves to the CWD executable
        assert plugin_config.resolve_agy_binary(plugin_config.PluginSettings(binary="./agy")) == str(cwd_agy)

    def test_resolve_extra_args(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(plugin_config, "_is_windows", lambda: False)
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ARGS", "--flag 'hello world' --verbose")
        assert plugin_config.resolve_extra_args() == ("--flag", "hello world", "--verbose")

        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ARGS", "--unterminated 'quote")
        assert plugin_config.resolve_extra_args() == ()

    def test_split_windows_args_and_resolve_extra_args_on_windows(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert plugin_config._split_windows_args(
            r'--gemini-dir "C:\Users\Alice Smith\.gemini" --flag="a b" --plain C:\Tools\agy'
        ) == [
            "--gemini-dir",
            r"C:\Users\Alice Smith\.gemini",
            "--flag=a b",
            "--plain",
            r"C:\Tools\agy",
        ]
        assert plugin_config._split_windows_args(r'--msg "say \"hi\"" --dir "C:\App\\"') == [
            "--msg",
            'say "hi"',
            "--dir",
            "C:\\App\\",
        ]
        with pytest.raises(ValueError):
            plugin_config._split_windows_args('--dir "C:\\unterminated')

        monkeypatch.setattr(plugin_config, "_is_windows", lambda: True)
        monkeypatch.setenv(
            "HERMES_ANTIGRAVITY_ACP_ARGS",
            r'--gemini-dir "C:\Users\Alice Smith\.gemini" --label="foo bar"',
        )
        assert plugin_config.resolve_extra_args() == (
            "--gemini-dir",
            r"C:\Users\Alice Smith\.gemini",
            "--label=foo bar",
        )
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ARGS", '--bad "unterminated')
        assert plugin_config.resolve_extra_args() == ()

    def test_shared_model_constants_and_normalize_single_source_of_truth(self) -> None:
        import importlib.util
        import sys

        spec = importlib.util.spec_from_file_location(
            "hermes_antigravity_acp_ssot_test",
            PLUGIN_ROOT / "__init__.py",
        )
        assert spec is not None and spec.loader is not None
        init_mod = importlib.util.module_from_spec(spec)
        sys.modules["hermes_antigravity_acp_ssot_test"] = init_mod
        spec.loader.exec_module(init_mod)

        assert init_mod.FALLBACK_MODELS is init_mod._config.FALLBACK_MODELS
        assert init_mod.MODEL_ALIASES is init_mod._config.MODEL_ALIASES
        assert init_mod.REASONING_EFFORTS is init_mod._config.REASONING_EFFORTS
        assert init_mod._normalize_model_id_value is init_mod._config.normalize_model_id_value
        assert init_mod.FALLBACK_MODELS == plugin_config.FALLBACK_MODELS
        assert init_mod.MODEL_ALIASES == plugin_config.MODEL_ALIASES
        assert init_mod.REASONING_EFFORTS == plugin_config.REASONING_EFFORTS
        assert plugin_config.normalize_model_id_value("neon") == "gemini-4-neon"
        assert plugin_config.normalize_model_id_value("OPUS-high") == "claude-opus-5-5-high"
        assert plugin_config.normalize_model_id_value("unknown") is None

    def test_resolve_workspace_dir_precedence(self, isolated_hermes_env: dict[str, Path]) -> None:
        tmp_path = isolated_hermes_env["tmp_path"]
        hermes_home = isolated_hermes_env["hermes_home"]
        session_dir = tmp_path / "project-cwd"
        session_dir.mkdir()
        configured_dir = tmp_path / "configured-ws"

        settings_with_ws = plugin_config.PluginSettings(workspace_dir=str(configured_dir))
        assert plugin_config.resolve_workspace_dir(settings_with_ws, hermes_home, str(session_dir)) == session_dir.resolve()
        # Non-existent session_cwd falls back to settings.workspace_dir (auto-created)
        resolved_cfg = plugin_config.resolve_workspace_dir(
            settings_with_ws,
            hermes_home,
            str(tmp_path / "does-not-exist"),
        )
        assert resolved_cfg == configured_dir.resolve()
        assert configured_dir.is_dir()

        # Empty settings.workspace_dir falls back to <hermes_home>/plugin-data/antigravity-acp/workspace (0700)
        resolved_default = plugin_config.resolve_workspace_dir(
            plugin_config.PluginSettings(),
            hermes_home,
            None,
        )
        expected = (hermes_home / "plugin-data" / "antigravity-acp" / "workspace").resolve()
        assert resolved_default == expected
        assert expected.is_dir()
        if os.name != "nt":
            assert (expected.stat().st_mode & 0o777) == 0o700

    def test_resolve_attachment_dirs_collects_creates_legacy_and_excludes_cwd(
        self,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        tmp_path = isolated_hermes_env["tmp_path"]
        hermes_home = isolated_hermes_env["hermes_home"]
        cwd = tmp_path / "workspace"
        cwd.mkdir()

        enabled = plugin_config.PluginSettings(share_hermes_attachment_dirs=True)
        disabled = plugin_config.PluginSettings(share_hermes_attachment_dirs=False)

        # Disabled setting returns () and creates nothing
        assert plugin_config.resolve_attachment_dirs(disabled, hermes_home, cwd) == ()
        assert not (hermes_home / "attachments").exists()
        assert not (hermes_home / "cache").exists()

        # ensure_exists=False does not create directories on a fresh home
        assert plugin_config.resolve_attachment_dirs(enabled, hermes_home, cwd, ensure_exists=False) == ()
        assert not (hermes_home / "attachments").exists()
        assert not (hermes_home / "cache").exists()

        # Default (ensure_exists=True) auto-creates attachments and cache/{documents,images,audio} at 0700
        fresh_resolved = plugin_config.resolve_attachment_dirs(enabled, hermes_home, cwd)
        attachments = hermes_home / "attachments"
        docs = hermes_home / "cache" / "documents"
        images = hermes_home / "cache" / "images"
        audio = hermes_home / "cache" / "audio"
        assert fresh_resolved == (
            str(attachments.resolve()),
            str(docs.resolve()),
            str(images.resolve()),
            str(audio.resolve()),
        )
        for cache_dir in (attachments, docs, images, audio):
            assert cache_dir.is_dir()
            if os.name != "nt":
                assert (cache_dir.stat().st_mode & 0o777) == 0o700

        # Populated legacy dirs are honored via get_hermes_dir(home=other_home),
        # while an empty legacy dir stub does NOT shadow cache/<name>
        legacy_home = tmp_path / "other-hermes-home"
        legacy_home.mkdir()
        legacy_docs = legacy_home / "document_cache"
        legacy_docs.mkdir()
        (legacy_docs / "paper.pdf").write_bytes(b"%PDF-1.4\n")
        empty_legacy_images = legacy_home / "image_cache"
        empty_legacy_images.mkdir()  # Empty stub must NOT shadow cache/images
        legacy_audio = legacy_home / "audio_cache"
        legacy_audio.mkdir()
        (legacy_audio / "clip.ogg").write_bytes(b"OggS")

        legacy_resolved = plugin_config.resolve_attachment_dirs(enabled, legacy_home, cwd)
        assert legacy_resolved == (
            str((legacy_home / "attachments").resolve()),
            str(legacy_docs.resolve()),
            str((legacy_home / "cache" / "images").resolve()),
            str(legacy_audio.resolve()),
        )

        # Excludes cwd itself and paths already inside cwd
        assert plugin_config.resolve_attachment_dirs(enabled, hermes_home, attachments) == (
            str(docs.resolve()),
            str(images.resolve()),
            str(audio.resolve()),
        )
        assert plugin_config.resolve_attachment_dirs(enabled, hermes_home, hermes_home) == ()

        # Read-only hermes_home fails open without raising OSError
        if os.name != "nt" and os.geteuid() != 0:
            ro_home = tmp_path / "readonly-hermes"
            ro_home.mkdir()
            ro_home.chmod(0o555)
            try:
                assert plugin_config.resolve_attachment_dirs(enabled, ro_home, cwd) == ()
            finally:
                ro_home.chmod(0o755)


class TestCleanAgyEnvAndArgv:
    def test_build_clean_agy_env_strips_secrets_and_ssh_and_disables_autoupdate(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini")
        monkeypatch.setenv("GOOGLE_API_KEY", "secret-google")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret")
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "claude-secret")
        monkeypatch.setenv("VERTEX_API_KEY", "vertex-secret")
        monkeypatch.setenv("HERMES_PROVIDER_TOKEN", "provider-secret")
        monkeypatch.setenv("SSH_CONNECTION", "10.0.0.1 1234 10.0.0.2 22")
        monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh.sock")
        monkeypatch.setenv("API_KEY", "generic-secret")
        monkeypatch.setenv("CUSTOM_UNSAFE_SECRET", "do-not-pass")
        monkeypatch.setenv("LANG", "en_US.UTF-8")
        monkeypatch.setenv("LC_CTYPE", "en_US.UTF-8")

        custom_tmp = isolated_hermes_env["tmp_path"] / "agy-tmp"
        env = process_supervisor.build_clean_agy_env(
            gemini_dir="/ignored/in/env",
            temp_dir=str(custom_tmp),
        )

        for forbidden in (
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "VERTEX_API_KEY",
            "HERMES_PROVIDER_TOKEN",
            "SSH_CONNECTION",
            "SSH_AUTH_SOCK",
            "API_KEY",
            "CUSTOM_UNSAFE_SECRET",
        ):
            assert forbidden not in env

        assert env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "1"
        assert env["LANG"] == "en_US.UTF-8"
        assert env["LC_CTYPE"] == "en_US.UTF-8"
        assert env["TMPDIR"] == str(custom_tmp)
        assert env["HOME"] == str(isolated_hermes_env["home"])

    def test_build_clean_agy_env_uses_real_passwd_home_when_env_flag_unset(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import pwd

        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)
        env = process_supervisor.build_clean_agy_env()
        assert env["HOME"] == pwd.getpwuid(os.getuid()).pw_dir

    def test_build_agy_argv_flags(self, tmp_path: Path) -> None:
        settings = plugin_config.PluginSettings(
            include_default_customizations=False,
            gemini_dir=str(tmp_path / "custom-gemini"),
        )
        argv = process_supervisor.build_agy_argv("/usr/bin/agy", settings)
        assert argv == [
            "/usr/bin/agy",
            "acp",
            "--include-default-customizations=false",
            "--gemini-dir",
            str(tmp_path / "custom-gemini"),
        ]

        # Respects include_default_customizations=True and existing flags in extra_args
        settings_inc = plugin_config.PluginSettings(include_default_customizations=True)
        argv2 = process_supervisor.build_agy_argv(
            "/usr/bin/agy",
            settings_inc,
            extra_args=("acp", "--verbose"),
        )
        assert argv2 == ["/usr/bin/agy", "acp", "--verbose"]
