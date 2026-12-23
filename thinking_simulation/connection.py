"""Load endpoint credentials and run an isolated, tool-free Claude Code call."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import time


def stream_events(output: str | bytes | None) -> list[dict]:
    """Read complete JSONL events, including a timeout's partial stdout."""
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    events = []
    for line in (output or "").splitlines():
        if line.strip().startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def reported_usage(events: list[dict]) -> tuple[dict, bool]:
    """Prefer terminal totals; otherwise retain observed message usage as partial."""
    results = [event for event in events if event.get("type") == "result"]
    if results and results[-1].get("modelUsage"):
        return results[-1]["modelUsage"], not results[-1].get("is_error", False)
    messages = {}
    fields = {"input_tokens": "inputTokens", "output_tokens": "outputTokens",
              "cache_read_input_tokens": "cacheReadInputTokens",
              "cache_creation_input_tokens": "cacheCreationInputTokens", "thinking_tokens": "thinkingTokens"}
    for index, event in enumerate(events):
        message = event.get("message", {})
        if event.get("type") != "assistant" or not message.get("usage"):
            continue
        key = message.get("id", f"event-{index}")
        model = message.get("model", "unreported-model")
        saved = messages.setdefault(key, {"model": model, "usage": {}})["usage"]
        for wire_name, name in fields.items():
            value = message["usage"].get(wire_name)
            if type(value) is int and value >= 0:
                saved[name] = max(saved.get(name, 0), value)
    totals: dict[str, dict] = {}
    for message in messages.values():
        target = totals.setdefault(message["model"], {})
        for name, count in message["usage"].items():
            target[name] = target.get(name, 0) + count
    return totals, False


class CallError(RuntimeError):
    """A failed generation together with any token usage observed before failure."""

    def __init__(self, message: str, model_usage: dict, usage_complete: bool):
        super().__init__(message)
        self.model_usage = model_usage
        self.usage_complete = usage_complete


def read_env(path: Path) -> dict[str, str]:
    """Read literal dotenv values without executing shell expressions."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


@dataclass(frozen=True)
class Connection:
    """Connection values; the secret is excluded from repr and persisted metadata."""

    executable: Path
    env_file: Path
    base_url: str
    model: str
    max_output_tokens: int = 12000
    timeout_seconds: int = 600

    def call(self, content: list[dict], prompt: str, directory: Path) -> dict:
        """Run one generation with temporary CLI state; keep response text in memory."""
        directory.mkdir(parents=True, exist_ok=True)
        values = read_env(self.env_file)
        token = (values.get("ANTHROPIC_AUTH_TOKEN") or values.get("ANTHROPIC_API_KEY")
                 or values.get("COSERVE_API_KEY") or values.get("KIMI_API_KEY"))
        if not token:
            raise ValueError("No supported API credential in --env-file")
        environment = os.environ.copy()
        for name in list(environment):
            if name.startswith(("ANTHROPIC_", "CLAUDE_CODE_")) or name == "CLAUDECODE":
                environment.pop(name)
        for name in ["config", "temp", "appdata", "localappdata"]:
            (directory / name).mkdir(exist_ok=True)
        environment.update({
            "ANTHROPIC_API_KEY": token,
            "ANTHROPIC_AUTH_TOKEN": token,
            "ANTHROPIC_BASE_URL": self.base_url,
            "ANTHROPIC_MODEL": self.model,
            "ANTHROPIC_DEFAULT_FABLE_MODEL": self.model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": self.model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": self.model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": self.model,
            "CLAUDE_CODE_SUBAGENT_MODEL": self.model,
            "CLAUDE_CONFIG_DIR": str(directory / "config"),
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(self.max_output_tokens),
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "APPDATA": str(directory / "appdata"),
            "LOCALAPPDATA": str(directory / "localappdata"),
            "TEMP": str(directory / "temp"),
            "TMP": str(directory / "temp"),
        })
        command = [str(self.executable), "--bare", "--print", "--verbose",
                   "--input-format", "stream-json", "--output-format", "stream-json",
                   "--model", self.model, "--effort", "high", "--tools", "",
                   "--disable-slash-commands", "--strict-mcp-config",
                   "--no-session-persistence", "--system-prompt", prompt]
        wire = json.dumps({"type": "user", "message": {"role": "user", "content": content}},
                          ensure_ascii=False) + "\n"
        started = time.monotonic()
        try:
            completed = subprocess.run(command, input=wire, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", env=environment,
                                       cwd=directory, timeout=self.timeout_seconds,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as error:
            usage, complete = reported_usage(stream_events(error.stdout))
            raise CallError(f"Claude Code timed out after {self.timeout_seconds}s", usage, complete) from error
        stdout = completed.stdout.replace(token, "<redacted>")
        stderr = completed.stderr.replace(token, "<redacted>")
        events = stream_events(stdout)
        results = [x for x in events if x.get("type") == "result"]
        if completed.returncode or not results or results[-1].get("is_error"):
            detail = str(results[-1].get("result", "")) if results else stderr or stdout
            usage, complete = reported_usage(events)
            raise CallError(f"Claude Code failed ({completed.returncode}): {detail[-1600:]}", usage, complete)
        result = results[-1]
        if result.get("stop_reason") == "max_tokens":
            raise CallError("Generation reached max_tokens; raise --max-output-tokens",
                            result.get("modelUsage", {}), True)
        result["wall_seconds"] = round(time.monotonic() - started, 2)
        result["response_models"] = sorted({event["message"]["model"] for event in events
                                             if event.get("type") == "assistant"
                                             and event.get("message", {}).get("model")})
        result["agent_version"] = next((event.get("claude_code_version") for event in events
                                         if event.get("type") == "system" and event.get("subtype") == "init"), None)
        return result
