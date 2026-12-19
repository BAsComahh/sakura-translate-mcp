"""Command-line interface for stdio serving, configuration and diagnostics."""

import argparse
import asyncio
import json
import platform
import sys
from pathlib import Path

import httpx

from . import __version__
from .config import CONFIG_NAME, load_config
from .download import PRESETS, download
from .lifecycle import LlamaServerManager


def client_config(path: Path | None) -> dict:
    server = {"command": "sakura-translate-mcp", "args": ["serve"]}
    if path:
        server["env"] = {"SAKURA_TRANSLATE_CONFIG": str(path.resolve())}
    return {"mcpServers": {"sakura_translate_mcp": server}}


async def doctor() -> dict:
    config = load_config()
    manager = LlamaServerManager(config)
    health = await manager.probe_health()
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "config_file": str(config.config_file) if config.config_file else None,
        "backend": "managed" if config.managed_mode else "external",
        "prompt_profile": config.default_prompt_profile,
        **health,
        "client_config": client_config(config.config_file),
    }


def init(path: Path, mode: str, force: bool) -> None:
    path = path.expanduser().absolute()
    if mode == "external":
        backend = 'base_url = "http://127.0.0.1:11434/v1"\nmodel_alias = "qwen3:8b"'
        profile = "generic"
    else:
        backend = (
            'llama_server_path = "llama-server"\n'
            f'model_path = "./models/{PRESETS["v2.0beta1-q6k"].filename}"\n'
            'model_alias = "Sakura-14B-Qwen3-v2.0beta1-Q6_K"\n'
            'host = "127.0.0.1"\nport = 8082\ndevice = ""\n'
            "parallel_slots = 4\nidle_timeout_seconds = 600\n"
            "conflict_check_ports = [8080]\ndisable_reasoning = true\nextra_args = []"
        )
        profile = "sakura_v2"
    template = f"""[backend]
{backend}

[translation]
default_prompt_profile = "{profile}"
default_source_lang = "ja"
default_target_lang = "zh-CN"

[storage]
cache_dir = "./.cache"
log_dir = "./logs"
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists. Use --force to replace it.")
    with path.open("w" if force else "x", encoding="utf-8") as file:
        file.write(template)
    print(f"Wrote {path}. Adjust the backend and model as needed.")
    print("Antigravity / Claude Code / Cursor (with sakura-translate-mcp on PATH)")
    print(json.dumps(client_config(path), indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="sakura-translate-mcp",
        description="Local translation over MCP stdio (default command: serve)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="Serve MCP over stdin/stdout")
    diagnostics = commands.add_parser(
        "doctor", help="Inspect the configured backend without starting it"
    )
    diagnostics.add_argument("--json", action="store_true", help="Print a JSON report")
    setup = commands.add_parser("init", help="Create TOML and print MCP client JSON")
    setup.add_argument("--mode", choices=["managed", "external"], default="managed")
    setup.add_argument("--output", type=Path, default=Path(CONFIG_NAME))
    setup.add_argument("--force", action="store_true")
    fetch = commands.add_parser("download", help="Download and verify an official Sakura GGUF")
    fetch.add_argument("preset", choices=PRESETS, nargs="?", default="v2.0beta1-q6k")
    fetch.add_argument("--mirror", nargs="?", const="hf-mirror.com", default="huggingface.co")
    fetch.add_argument("--output-dir", type=Path, default=Path("models"))
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            init(args.output, args.mode, args.force)
        elif args.command == "doctor":
            report = asyncio.run(doctor())
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                for key, value in report.items():
                    print(f"{key:26} {json.dumps(value) if isinstance(value, dict) else value}")
        elif args.command == "download":
            preset = PRESETS[args.preset]
            print(
                f"Downloading {preset.filename} ({preset.size:,} bytes). Re-run to resume.",
                file=sys.stderr,
            )
            destination = download(preset, args.output_dir.expanduser(), args.mirror)
            print(f"Verified SHA-256 {preset.sha256}  {destination}")
        else:
            from .server import mcp

            mcp.run(transport="stdio")
    except (OSError, ValueError, httpx.HTTPError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
