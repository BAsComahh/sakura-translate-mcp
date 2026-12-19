"""Resumable GGUF downloads. Sizes and LFS SHA-256s from SakuraLLM's HF trees."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class Preset:
    repo: str
    filename: str
    size: int
    sha256: str


V2 = "SakuraLLM/Sakura-14B-Qwen3-v2.0beta1-GGUF"
V1 = "SakuraLLM/Sakura-14B-Qwen2.5-v1.0-GGUF"
PRESETS = {
    "v2.0beta1-q6k": Preset(
        V2,
        "sakura-14b-qwen3-v2.0beta1-q6k.gguf",
        12121936160,
        "ae8aa7728cd18137fb7cbec8a306c9c92051739f54f351f04e2ea61537ad826e",
    ),
    "v2.0beta1-q4km": Preset(
        V2,
        "sakura-14b-qwen3-v2.0beta1-q4km.gguf",
        9001751840,
        "29d1be99ba2ed38de296ec6979e398029bc6664a4f7c93c8142d6a0fcaeea98b",
    ),
    "v1.0-q6k": Preset(
        V1,
        "sakura-14b-qwen2.5-v1.0-q6k.gguf",
        12124683584,
        "2c1fc22a43c15cc42cf1443822115b979c2f9143671f5369df0158d9fc184b77",
    ),
    "v1.0-q4km": Preset(
        V1,
        "sakura-14b-qwen2.5-v1.0-q4km.gguf",
        8988110144,
        "c87697cd9c7898464426cb7a1ec5e220755affaa08096766e8d20de1853c2063",
    ),
}


def _verify(path: Path, preset: Preset) -> None:
    if path.stat().st_size != preset.size:
        raise ValueError(f"Unexpected size for {path}. Retry to resume an incomplete download.")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != preset.sha256:
            raise ValueError(f"SHA-256 mismatch. Remove the corrupt file {path} and retry.")


def download(preset: Preset, directory: Path, mirror: str = "huggingface.co") -> Path:
    root = mirror.rstrip("/")
    if "://" not in root:
        root = "https://" + root
    if not root.startswith("https://"):
        raise ValueError("Use an HTTPS mirror.")
    url = f"{root}/{preset.repo}/resolve/main/{preset.filename}"
    destination = directory / preset.filename
    directory.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        _verify(destination, preset)
        return destination
    part = destination.with_suffix(".gguf.part")
    offset = part.stat().st_size if part.exists() else 0
    if offset < preset.size:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with httpx.stream(
            "GET", url, headers=headers, timeout=90, follow_redirects=True
        ) as response:
            response.raise_for_status()
            if response.status_code == 206:
                match = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                )
                if not match or tuple(map(int, match.groups())) != (
                    offset,
                    preset.size - 1,
                    preset.size,
                ):
                    raise ValueError("Unexpected Content-Range. Retry with another mirror.")
            elif response.status_code == 200:
                offset = 0
            else:
                raise ValueError(f"Unexpected download response HTTP {response.status_code}")
            with part.open("ab" if offset else "wb") as file:
                for chunk in response.iter_bytes(1024 * 1024):
                    if file.tell() + len(chunk) > preset.size:
                        raise ValueError("Response exceeds expected model size. Check the mirror.")
                    file.write(chunk)
    _verify(part, preset)
    part.replace(destination)
    return destination
