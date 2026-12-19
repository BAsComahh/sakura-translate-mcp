import os
from pathlib import Path

import pytest

from sakura_translate_mcp.cache import TranslationStore
from sakura_translate_mcp.client import TranslationEngine
from sakura_translate_mcp.config import ServerConfig
from sakura_translate_mcp.lifecycle import LlamaServerManager


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("SAKURA_TRANSLATE_", "TRANSLATE_MCP_")):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")


@pytest.fixture
async def engine(tmp_path):
    c = ServerConfig(base_url="http://localhost:9999/v1", api_key="fake-key")
    manager = LlamaServerManager(c)
    engine = TranslationEngine(c, manager, TranslationStore(tmp_path / "cache.db"))
    yield engine
    await engine.close()
    await manager.shutdown()
