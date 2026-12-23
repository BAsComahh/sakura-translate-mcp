import json
from pathlib import Path

import pytest

from sakura_translate_mcp.cli import main
from sakura_translate_mcp.config import CONFIG_NAME, ServerConfig, load_config


def test_defaults(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    monkeypatch.setattr("shutil.which", lambda name: str(binary))
    c = load_config()
    assert c.managed_mode and c.config_file is None
    assert c.llama_server_path == binary
    assert c.openai_base_url == "http://127.0.0.1:8082/v1"
    assert c.cache_db_path == tmp_path / ".cache/cache.db"
    assert not c.device and c.default_prompt_profile == "sakura_v2"


def test_priority(tmp_path, monkeypatch):
    home = Path.home() / ".config/sakura-translate-mcp/config.toml"
    home.parent.mkdir(parents=True)
    home.write_text('[backend]\nport=8181\nmodel_path="./test.gguf"\n', encoding="utf-8-sig")
    assert load_config().model_path == home.parent / "test.gguf"
    Path(CONFIG_NAME).write_text("[backend]\nport=8282")
    assert load_config().port == 8282
    monkeypatch.setenv("SAKURA_TRANSLATE_CONFIG", str(home))
    assert load_config().port == 8181
    monkeypatch.setenv("TRANSLATE_MCP_PORT", "9999")
    assert load_config().port == 9999
    monkeypatch.setenv("SAKURA_TRANSLATE_PORT", "8888")
    monkeypatch.setenv("TRANSLATE_MCP_PARALLEL", "5")
    monkeypatch.setenv("SAKURA_TRANSLATE_EXTRA_ARGS", '["--no-mmap","--foo"]')
    monkeypatch.setenv("SAKURA_TRANSLATE_CONFLICT_CHECK_PORTS", "123,456")
    monkeypatch.setenv("SAKURA_TRANSLATE_AUTO_START", "off")
    monkeypatch.setenv("SAKURA_TRANSLATE_PROMPT_PROFILE", "sakura_v1")
    c = load_config()
    assert (c.port, c.parallel_slots, c.auto_start, c.default_prompt_profile) == (
        8888,
        5,
        False,
        "sakura_v1",
    )
    assert c.extra_args == ["--no-mmap", "--foo"] and c.conflict_check_ports == [123, 456]


def test_external(monkeypatch):
    monkeypatch.setenv("SAKURA_TRANSLATE_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("SAKURA_TRANSLATE_API_KEY", "private")
    c = load_config()
    assert not c.managed_mode and c.openai_base_url == "http://localhost:11434/v1"
    assert c.headers == {"Authorization": "Bearer private"}
    assert "private" not in repr(c) and "private" not in c.model_dump_json()


@pytest.mark.parametrize(
    "options",
    [
        {"port": 0},
        {"parallel_slots": 0},
        {"default_prompt_profile": "wrong"},
        {"base_url": "https://key@localhost"},
    ],
)
def test_invalid(options):
    with pytest.raises(ValueError):
        ServerConfig(**options)


def test_explicit_config_missing(monkeypatch):
    monkeypatch.setenv("SAKURA_TRANSLATE_CONFIG", "missing.toml")
    with pytest.raises(FileNotFoundError):
        load_config()


@pytest.mark.parametrize("mode", ["managed", "external"])
def test_init(mode, capsys, tmp_path):
    path = tmp_path / "folder/custom.toml"
    args = ["init", "--mode", mode, "--output", str(path)]
    main(args)
    output = capsys.readouterr().out
    snippet = json.loads(output[output.index("{") :])
    assert snippet["mcpServers"]["sakura_translate_mcp"]["env"]["SAKURA_TRANSLATE_CONFIG"] == str(
        path
    )
    c = load_config(path)
    assert c.managed_mode == (mode == "managed") and c.cache_dir == path.parent / ".cache"
    with pytest.raises(SystemExit, match="1"):
        main(args)
    main([*args, "--force"])


def test_help_doctor(capsys, monkeypatch):
    with pytest.raises(SystemExit, match="0"):
        main(["--help"])
    assert "download" in capsys.readouterr().out

    async def fake(self):
        return {"healthy": False}

    monkeypatch.setattr("sakura_translate_mcp.cli.LlamaServerManager.probe_health", fake)
    main(["doctor", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["backend"] == "managed" and report["client_config"] and report["python"]


def test_example():
    path = Path(__file__).resolve().parents[1] / "sakura-translate-mcp.example.toml"
    assert load_config(path).model_alias == ServerConfig().model_alias


def test_model_profiles(tmp_path, monkeypatch):
    cfg_path = tmp_path / "multi.toml"
    cfg_path.write_text(
        """
default_model = "sakura"

[backend]
port = 8082
ctx_size = 8192

[models.sakura]
description = "Japanese game translation"
model_path = "./sakura.gguf"
default_prompt_profile = "sakura_v2"
default_source_lang = "ja"

[models.qwen_en]
description = "English modpack translation"
model_path = "./qwen27b.gguf"
model_alias = "Qwen-27B"
ctx_size = 16384
default_prompt_profile = "generic"
default_source_lang = "en"
default_target_lang = "zh-CN"

[models.remote]
base_url = "http://127.0.0.1:11434/v1"
model_alias = "hunyuan-mt"
api_key_env = "REMOTE_TRANS_KEY"
default_prompt_profile = "generic"
default_source_lang = "en"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("REMOTE_TRANS_KEY", "secret-token")
    c = load_config(cfg_path)
    assert c.active_model == "sakura"
    assert c.default_prompt_profile == "sakura_v2"
    assert c.default_source_lang == "ja"
    assert c.model_path == (tmp_path / "sakura.gguf").resolve()
    assert c.model_alias == "sakura"

    qwen = c.with_model_profile("qwen_en")
    assert qwen.active_model == "qwen_en"
    assert qwen.model_alias == "Qwen-27B"
    assert qwen.ctx_size == 16384
    assert qwen.default_prompt_profile == "generic"
    assert qwen.default_source_lang == "en"
    assert qwen.managed_mode is True

    remote = c.with_model_profile("remote")
    assert remote.managed_mode is False
    assert remote.openai_base_url == "http://127.0.0.1:11434/v1"
    assert remote.headers == {"Authorization": "Bearer secret-token"}

    back_to_local = remote.with_model_profile("sakura")
    assert back_to_local.managed_mode is True
    assert back_to_local.headers == {}

    listed = c.available_models()
    assert [m["name"] for m in listed] == ["sakura", "qwen_en", "remote"]
    assert listed[0]["active"] is True and listed[0]["is_default"] is True
    assert listed[1]["active"] is False and listed[1]["managed_mode"] is True
    assert listed[2]["managed_mode"] is False

    with pytest.raises(ValueError, match="Unknown model profile"):
        c.with_model_profile("missing")


def test_model_profile_endpoint_credentials_and_pristine_baseline(tmp_path, monkeypatch):
    cfg_path = tmp_path / "models.toml"
    cfg_path.write_text(
        """
default_model = "private"
[backend]
base_url = "http://base.example.test/v1"
model_alias = "base"
ctx_size = 4096
[translation]
default_prompt_profile = "generic"
default_source_lang = "en"
[models.private]
base_url = "http://private.example.test/v1"
api_key_env = "PRIVATE_TEST_KEY"
ctx_size = 16384
default_source_lang = "ja"
[models.public]
base_url = "http://public.example.test/v1"
[models.same]
base_url = "http://base.example.test/v1"
[models.local]
model_path = "./local.gguf"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("SAKURA_TRANSLATE_API_KEY", "base-test-key")
    monkeypatch.setenv("PRIVATE_TEST_KEY", "private-test-key")
    default = load_config(cfg_path)
    assert default.active_model == "private"
    assert default.headers == {"Authorization": "Bearer private-test-key"}
    public = default.with_model_profile("public")
    assert public.openai_base_url == "http://public.example.test/v1"
    assert public.headers == {}
    assert public.ctx_size == 4096 and public.default_source_lang == "en"
    same = public.with_model_profile("same")
    assert same.headers == {"Authorization": "Bearer base-test-key"}
    assert public.with_model_profile("private").headers == default.headers
    assert same.with_model_profile("local").headers == {}
    listed = {m["name"]: m for m in default.available_models()}
    assert listed["public"]["default_source_lang"] == "en"
    assert listed["private"]["active"] and not listed["public"]["active"]
