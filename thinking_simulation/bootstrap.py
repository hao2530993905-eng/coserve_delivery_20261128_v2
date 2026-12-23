"""Install a project-local Claude Code binary and inspect the configured endpoint."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import tarfile
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
from connection import read_env


def install(env_file: Path, version: str) -> None:
    package = "@anthropic-ai/claude-code-win32-x64"
    runtime = ROOT / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://registry.npmjs.org/{package.replace('/', '%2f')}/{version}",
        timeout=45,
    ) as response:
        metadata = json.load(response)
    archive = runtime / f"claude-code-win32-x64-{version}.tgz"
    if not archive.exists():
        print(f"Downloading Claude Code {version}", flush=True)
        urllib.request.urlretrieve(metadata["dist"]["tarball"], archive)
    algorithm, expected = metadata["dist"]["integrity"].split("-", 1)
    actual = base64.b64encode(hashlib.new(algorithm, archive.read_bytes()).digest()).decode()
    if actual != expected:
        raise RuntimeError("Claude Code package integrity mismatch")
    destination = runtime / f"claude-code-{version}"
    destination.mkdir(exist_ok=True)
    with tarfile.open(archive, "r:gz") as source:
        source.extractall(destination, filter="data")
    executables = list(destination.rglob("claude.exe"))
    if len(executables) != 1:
        raise RuntimeError(f"Expected one Claude executable, found {len(executables)}")
    config = {
        "claude_executable": str(executables[0]),
        "claude_code_version": version,
        "python_executable": sys.executable,
        "credential_source": str(env_file.resolve()),
        "model": read_env(env_file)["COSERVE_MODEL"],
        "base_url": read_env(env_file)["ANTHROPIC_BASE_URL"],
        "generation_type": "kimi_simulated_thinking",
        "is_original_reasoning": False,
    }
    (ROOT / "connection.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(config, ensure_ascii=False), flush=True)


def probe(env_file: Path) -> None:
    values = read_env(env_file)
    base = values["ANTHROPIC_BASE_URL"].rstrip("/")
    token = values.get("ANTHROPIC_AUTH_TOKEN") or values["COSERVE_API_KEY"]
    request = urllib.request.Request(
        base + "/v1/messages",
        data=json.dumps({
            "model": values["COSERVE_MODEL"],
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        }).encode(),
        headers={
            "Authorization": "Bearer " + token,
            "x-api-key": token,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            result = json.load(response)
        print(json.dumps({
            "status": "ok", "model": result.get("model"),
            "block_types": [b.get("type") for b in result.get("content", [])],
            "text": "".join(b.get("text", "") for b in result.get("content", [])),
            "stop_reason": result.get("stop_reason"),
        }, ensure_ascii=False), flush=True)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace").replace(token, "<redacted>")
        print(json.dumps({"status": error.code, "detail": detail[:1200]}, ensure_ascii=False))
    except urllib.error.URLError as error:
        print(json.dumps({"status": "connection_failed", "reason": str(error.reason)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["install", "probe"])
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--version", default="2.1.332")
    args = parser.parse_args()
    if args.action == "install":
        install(args.env_file, args.version)
    else:
        probe(args.env_file)
