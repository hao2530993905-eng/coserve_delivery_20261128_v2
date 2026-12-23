"""Read ms-swift Opus 5.5 rows and build evidence-bounded annotation inputs."""
from __future__ import annotations

import base64
import copy
from dataclasses import dataclass
import hashlib
import json
import mimetypes
from pathlib import Path, PurePosixPath
import re
import tarfile
from threading import Lock

GENERATION_TYPE = "simulated_opus55_thinking"
THINK = re.compile(r"\A(\s*<think>)(.*?)(</think>)(\r?\n)?", re.DOTALL)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_thinking(message: dict) -> tuple[str, str]:
    """Return the original summary and the exact action text after a think prefix."""
    content = message.get("content") or ""
    reason = message.get("reasoning_content") or ""
    if not isinstance(content, str) or not isinstance(reason, str):
        raise ValueError("Opus ms-swift content/reasoning_content must be strings or null")
    match = THINK.match(content)
    if match:
        embedded = match.group(2)
        if reason.strip() and embedded.strip() != reason.strip():
            raise ValueError("reasoning_content and the leading <think> block disagree")
        return reason or embedded.strip(), content[match.end():]
    return reason, content


def identify_opus55(record: dict) -> str | None:
    """Prefer explicit provenance; use this package's Claude tool IDs for imageless rows."""
    images = record.get("images", [])
    if any("/train2_opus55/" in "/" + str(path).replace("\\", "/") for path in images):
        return "images/train2_opus55"
    explicit = str(record.get("source_model") or record.get("model") or "").lower()
    if explicit in ("claude-opus-5-5", "claude-opus-5.5", "opus5.5", "opus55"):
        return "explicit_model"
    # This is a package-specific fallback, not a universal Claude version detector.
    calls = [call.get("id", "") for message in record.get("messages", [])
             for call in message.get("tool_calls", [])]
    if not images and calls and all(item.startswith("toolu_") for item in calls):
        return "imageless_toolu_ids_package_heuristic"
    return None


def validate(record: dict) -> None:
    if not isinstance(record.get("id"), str) or not record["id"]:
        raise ValueError("Expected a nonempty ms-swift id")
    if not isinstance(record.get("messages"), list) or not record["messages"]:
        raise ValueError("Expected a nonempty messages array")
    if not isinstance(record.get("images", []), list):
        raise ValueError("images must be an array")
    marker_count = 0
    for message in record["messages"]:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError("Invalid message role")
        content = message.get("content") or ""
        if not isinstance(content, str):
            raise ValueError("This adapter accepts string ms-swift message content")
        marker_count += content.count("<image>")
        if message["role"] == "assistant":
            summary, action = split_thinking(message)
            if "<image>" in summary:
                raise ValueError("An image marker inside a reasoning summary is unsupported")
        for call in message.get("tool_calls", []):
            function = call.get("function", {})
            if not isinstance(function.get("arguments"), str):
                raise ValueError("Tool arguments must remain JSON strings")
            json.loads(function["arguments"])
    if marker_count != len(record.get("images", [])):
        raise ValueError("<image> count does not match images array")


def slots(record: dict, target: str = "all") -> list[dict]:
    if target not in ("all", "summaries", "missing"):
        raise ValueError("target must be all, summaries, or missing")
    found = []
    for index, message in enumerate(record["messages"]):
        if message["role"] != "assistant":
            continue
        summary, action = split_thinking(message)
        if not action.strip() and not message.get("tool_calls"):
            continue
        if target == "summaries" and not summary.strip():
            continue
        if target == "missing" and summary.strip():
            continue
        found.append({"slot_id": f"message_{index}", "message_index": index,
                      "source_kind": "summary" if summary.strip() else "missing"})
    return found


def _with_thinking(content: str, text: str) -> str:
    """Preserve the entire suffix, including whitespace after the closing tag."""
    match = THINK.match(content)
    if match:
        return content[:match.start(2)] + "\n" + text + "\n" + content[match.end(2):]
    block = "<think>\n" + text + "\n</think>"
    return block + "\n" + content if content else block


def set_thinking(record: dict, slot: dict, text: str) -> None:
    """Clean rows use inline tags only. Mirror the text for legacy dual-field rows."""
    message = record["messages"][slot["message_index"]]
    if message["role"] != "assistant" or "content" not in message:
        raise ValueError("Expected an assistant message with a content field")
    message["content"] = _with_thinking(message["content"] or "", text)
    if "reasoning_content" in message:
        message["reasoning_content"] = text


def verify(source: dict, output: dict, positions: list[dict]) -> dict:
    """Require that only the selected reasoning fields differ from the source."""
    restored = copy.deepcopy(output)
    for slot in positions:
        index = slot["message_index"]
        original = source["messages"][index]
        changed = restored["messages"][index]
        if original.keys() != changed.keys():
            raise ValueError(f"Message field names changed: {slot['slot_id']}")
        text, action = split_thinking(changed)
        if not text.strip() or not THINK.match(changed.get("content") or ""):
            raise ValueError(f"Unfilled reasoning: {slot['slot_id']}")
        if "reasoning_content" in changed and changed["reasoning_content"] != text:
            raise ValueError("reasoning_content is out of sync with <think>")
        if (action != split_thinking(original)[1]
                or changed["content"] != _with_thinking(original["content"] or "", text)):
            raise ValueError(f"Action text changed: {slot['slot_id']}")
        if {k: v for k, v in original.items() if k not in ("content", "reasoning_content")} != {
                k: v for k, v in changed.items() if k not in ("content", "reasoning_content")}:
            raise ValueError("Non-reasoning message fields changed")
        restored["messages"][index] = copy.deepcopy(original)
    if restored != source:
        raise ValueError("Non-target messages or top-level training fields changed")
    validate(output)
    return {"filled_positions": len(positions), "action_text_unchanged": True,
            "tools_and_images_unchanged": True, "other_content_unchanged": True}


def request_for_slot(record: dict, slot: dict, *, depends_on_previous: bool) -> tuple[dict, list[str]]:
    """Expose only prior messages, the current summary, and its fixed assistant action."""
    index = slot["message_index"]
    message = record["messages"][index]
    summary, action = split_thinking(message)
    # In dependent mode the current slot is still untouched; earlier slots may be synthetic.
    visible = copy.deepcopy(record["messages"][:index])
    marker_count = sum((item.get("content") or "").count("<image>") for item in visible)
    paths = record.get("images", [])[:marker_count]
    image_index = 0
    for item in visible:
        def replace_marker(_match):
            nonlocal image_index
            path = paths[image_index]
            image_index += 1
            return f"[observed_image_{image_index}: {path}]"
        item["content"] = re.sub(r"<image>", replace_marker, item.get("content") or "")
    payload = {
        "task_id": record["id"], "trajectory_format": "opus55_msswift",
        "generation_type": GENERATION_TYPE, "is_original_reasoning": False,
        "depends_on_previous_thinking": depends_on_previous,
        "tools_reference": record.get("tools", []), "visible_messages": visible,
        "slot": {**slot, "original_summary": summary,
                 "summary_characters": len(summary), "original_full_reasoning_tokens": None,
                 "next_fixed_assistant_action": {"role": "assistant", "content": action,
                                                 "tool_calls": message.get("tool_calls", [])}},
        "observed_images": [{"image_id": f"observed_image_{i + 1}", "path": path}
                            for i, path in enumerate(paths)],
        "constraint": "Simulate task analysis at the current execution position, continuing from the preceding history and current summary. Results after the fixed action and future messages are not visible.",
    }
    return payload, paths


def parse_completion(text: str, task_id: str, slot_id: str) -> str:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Completion must be a JSON object")
    if result.get("task_id") != task_id or result.get("slot_id") != slot_id:
        raise ValueError("Completion task_id/slot_id does not match this request")
    if result.get("generation_type") != GENERATION_TYPE or result.get("is_original_reasoning") is not False:
        raise ValueError("Completion lacks its synthetic provenance label")
    reasoning = result.get("thinking")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("Completion thinking is empty")
    if "<think>" in reasoning or "</think>" in reasoning:
        raise ValueError("Return plain text in thinking, without <think> tags")
    return reasoning.strip()


class ImageStore:
    """Read image bytes from an extracted package or directly from images.tar."""

    def __init__(self, root: Path, archive: Path | None):
        self.root = root.resolve()
        self.archive = archive
        self._members: dict[str, tarfile.TarInfo] | None = None
        self._lock = Lock()

    def _name(self, name: str) -> str:
        path = PurePosixPath(name.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or ":" in name:
            raise ValueError(f"Expected a package-relative image path: {name}")
        return str(path)

    def _member(self, name: str) -> tarfile.TarInfo:
        with self._lock:
            if self._members is None:
                if not self.archive or not self.archive.is_file():
                    raise ValueError(f"Image not found: {self.root / name}; provide --images-root/--images-tar")
                # The delivered .tar is uncompressed: index once, then seek per image.
                with tarfile.open(self.archive, "r:") as source:
                    self._members = {item.name.removeprefix("./"): item for item in source if item.isfile()}
        if name not in self._members:
            raise ValueError(f"Image missing in archive: {name}")
        return self._members[name]

    def require(self, name: str) -> None:
        name = self._name(name)
        if not (self.root / name).is_file():
            self._member(name)

    def read(self, name: str) -> bytes:
        name = self._name(name)
        path = self.root / name
        if path.is_file():
            return path.read_bytes()
        member = self._member(name)
        # Each reader has its own file handle; workers never share a tar seek cursor.
        with self.archive.open("rb") as source:
            source.seek(member.offset_data)
            data = source.read(member.size)
        if len(data) != member.size:
            raise OSError(f"Truncated image archive entry: {name}")
        return data

    def content(self, paths: list[str]) -> tuple[list[dict], list[dict]]:
        blocks, descriptions = [], []
        for index, path in enumerate(paths, 1):
            data = self.read(path)
            mime = mimetypes.guess_type(path)[0] or "image/png"
            blocks.extend([{"type": "text", "text": f"observed_image_{index}: {path}"},
                           {"type": "image_url", "image_url": {
                               "url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")}}])
            descriptions.append({"image_id": f"observed_image_{index}", "path": path,
                                 "sha256": digest(data), "bytes": len(data)})
        return blocks, descriptions


@dataclass(frozen=True)
class SampleRef:
    source: Path
    line: int
    offset: int
    length: int
    sha256: str
    task_id: str
    detection: str

    @property
    def key(self) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", self.task_id).strip(".") or "task"
        return f"{safe}_row_{self.line:06d}"

    def read(self) -> dict:
        with self.source.open("rb") as stream:
            stream.seek(self.offset)
            raw = stream.read(self.length)
        if digest(raw) != self.sha256:
            raise ValueError(f"Input sample changed: {self.source}:{self.line}")
        return json.loads(raw.decode("utf-8-sig"))


def iter_rows(path: Path):
    """Stream large JSONL without loading the dataset into RAM; also accept one pretty JSON row."""
    with path.open("rb") as stream:
        if path.suffix.lower() == ".json":
            raw = stream.read()
            yield 1, 0, raw, json.loads(raw.decode("utf-8-sig"))
            return
        line = 0
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            line += 1
            if not raw.strip():
                raise ValueError(f"Blank line: {path}:{line}")
            try:
                record = json.loads(raw.decode("utf-8-sig"))
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"Invalid JSON at {path}:{line}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}:{line}")
            yield line, offset, raw, record
