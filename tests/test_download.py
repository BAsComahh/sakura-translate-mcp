import hashlib
from contextlib import nullcontext

import httpx
import pytest

from sakura_translate_mcp.download import PRESETS, Preset, download


@pytest.mark.parametrize("status", [200, 206])
def test_resume(monkeypatch, tmp_path, status):
    preset = Preset("test", "test.gguf", 6, hashlib.sha256(b"abcdef").hexdigest())
    part = tmp_path / "test.gguf.part"
    part.write_bytes(b"abc")

    def stream(method, url, headers, **kwargs):
        assert url.startswith("https://hf-mirror.com/") and headers["Range"] == "bytes=3-"
        return nullcontext(
            httpx.Response(
                status,
                content=b"def" if status == 206 else b"abcdef",
                headers={"Content-Range": "bytes 3-5/6"},
                request=httpx.Request(method, url),
            )
        )

    monkeypatch.setattr(httpx, "stream", stream)
    output = download(preset, tmp_path, "hf-mirror.com")
    assert output.read_bytes() == b"abcdef" and not part.exists()
    assert download(preset, tmp_path) == output
    assert len(PRESETS) == 4


def test_bad_hash(tmp_path):
    preset = Preset("test", "test.gguf", 3, "0" * 64)
    (tmp_path / "test.gguf.part").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        download(preset, tmp_path)
    assert not (tmp_path / "test.gguf").exists()
