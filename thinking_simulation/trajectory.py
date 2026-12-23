"""Build causally bounded requests and patch only empty thinking blocks."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re


def sha256(path: Path) -> str:
    """Return a source-file fingerprint."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


TURN_NAME = re.compile(r"turn_\d+\.stream\.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    """Read object records with physical line numbers in parser errors."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if any(not line.strip() for line in lines):
        raise ValueError(f"Blank physical line in {path}; source line numbering would be ambiguous")
    records = []
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: invalid JSON: {error.msg}") from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: expected one JSON object per line")
        records.append(record)
    return records


def read_events(path: Path) -> list[dict]:
    """Require Claude stream events, rejecting Gemini records before generation."""
    records = read_jsonl(path)
    if not records:
        raise ValueError(f"--format claude: empty trajectory: {path}")
    for number, event in enumerate(records, 1):
        kind = event.get("type")
        if not isinstance(kind, str) or kind.startswith("gemini_"):
            raise ValueError(f"--format claude: {path}:{number} is not a Claude stream event; check --format")
        if kind in ("assistant", "user") and not isinstance(event.get("message"), dict):
            raise ValueError(f"--format claude: {path}:{number} has no valid message object")
    return records


def task_files(directory: Path) -> list[Path]:
    """Require every declared Claude turn and reject another trajectory format."""
    sources = list(directory.glob("turn_*.stream.jsonl"))
    if not sources or any(not TURN_NAME.fullmatch(path.name) for path in sources):
        raise ValueError(f"--format claude: no complete turn_XX.stream.jsonl files in {directory}; check --format")
    sources.sort(key=lambda path: int(path.name.split("_")[1].split(".")[0]))
    numbers = [int(path.name.split("_")[1].split(".")[0]) for path in sources]
    result_path = directory / "result.json"
    declared = json.loads(result_path.read_text(encoding="utf-8-sig")).get("agent_turns") if result_path.exists() else None
    if declared is not None and (type(declared) is not int or declared < 1):
        raise ValueError(f"Invalid agent_turns in {result_path}")
    expected = list(range(1, (declared if declared is not None else numbers[-1]) + 1))
    if numbers != expected:
        raise ValueError(f"Task {directory.name} is missing or repeats turn files; expected {expected}, found {numbers}")
    return sources


def snapshot_files(directory: Path) -> dict[str, Path]:
    """List source files that determine Claude task generation inputs."""
    files = list(directory.glob("turn_*.stream.jsonl"))
    files.extend(directory / name for name in ("task.json", "conversation.json", "agent_instructions.md", "result.json")
                 if (directory / name).is_file())
    return {path.name: path for path in sorted(files)}


def task_metadata(directory: Path, events: dict[Path, list[dict]]) -> dict:
    """Read the original Claude task description for result metadata."""
    path = directory / "task.json"
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def set_thinking(events: list[dict], slot: dict, text: str) -> None:
    """Update only the in-memory context used by dependent generation."""
    events[slot["row"]]["message"]["content"][slot["block"]]["thinking"] = text


def slots(events: list[dict]) -> list[dict]:
    """Locate empty thinking blocks without touching existing reasoning."""
    found = []
    for row, event in enumerate(events):
        for index, block in enumerate(event.get("message", {}).get("content", [])):
            if isinstance(block, dict) and block.get("type") == "thinking" and not block.get("thinking"):
                found.append({"slot_id": f"line_{row + 1}_block_{index}",
                              "row": row, "block": index})
    return found


def visible_blocks(content: list, images: list[dict]) -> list:
    """Retain observations, moving image bytes to separately labelled image inputs."""
    visible = []
    for raw in content:
        if not isinstance(raw, dict):
            visible.append(raw)
            continue
        block = copy.deepcopy(raw)
        if block.get("type") == "thinking":
            if block.get("thinking"):
                visible.append({"type": "provided_thinking", "text": block["thinking"]})
            continue
        if block.get("type") == "image":
            image_id = f"image_{len(images) + 1}"
            images.append({"image_id": image_id, "block": block})
            visible.append({"type": "image_reference", "image_id": image_id})
        else:
            block.pop("signature", None)
            if isinstance(block.get("content"), list):
                block["content"] = visible_blocks(block["content"], images)
            visible.append(block)
    return visible


def observed(events: list[dict], images: list[dict]) -> list[dict]:
    """Exclude telemetry and final-result duplicates from the model-visible history."""
    history = []
    for line, event in enumerate(events, 1):
        if event.get("type") not in ("assistant", "user"):
            continue
        content = event.get("message", {}).get("content", [])
        if not isinstance(content, list):
            content = [{"type": "text", "text": str(content)}]
        blocks = visible_blocks(content, images)
        if blocks:
            history.append({"source_line": line, "role": event["type"],
                            "synthetic_context": event.get("isSynthetic", False), "content": blocks})
    return history


def thinking_metadata(events: list[dict], slot: dict) -> dict:
    """Associate preceding token updates with this thinking event without borrowing another step's counters."""
    event = events[slot["row"]]
    message = event.get("message", {})
    updates = []
    for row in range(slot["row"] - 1, -1, -1):
        previous = events[row]
        if previous.get("type") in ("assistant", "user") or previous.get("subtype") == "init":
            break
        if previous.get("type") != "system" or previous.get("subtype") != "thinking_tokens":
            continue
        if event.get("session_id") and previous.get("session_id") != event["session_id"]:
            continue
        value = previous.get("estimated_tokens")
        if type(value) is int and value >= 0:
            updates.append((row + 1, value))
    block_count = sum(isinstance(block, dict) and block.get("type") == "thinking"
                      for block in message.get("content", []))
    return {
        "model": message.get("model"), "message_id": message.get("id"),
        "thinking_duration_ms": event.get("thinking_duration_ms"),
        "thinking_display": event.get("thinking_display"),
        "estimated_tokens": updates[0][1] if updates else None,
        "token_count_kind": "stream_estimate" if updates else "unavailable",
        "token_count_scope": "thinking_block" if block_count == 1 else "assistant_event",
        "thinking_blocks_in_event": block_count,
        "token_estimate_source": {
            "field": "system/thinking_tokens.estimated_tokens",
            "last_update_source_line": updates[0][0] if updates else None,
            "update_count": len(updates), "aggregation": "last_cumulative_value",
        },
    }


def request_for_slot(source: Path, events: list[dict], slot: dict, *,
                     turn_context: dict[Path, list[dict]] | None = None) -> tuple[dict, list[dict]]:
    """Use the visible prefix and next action; optional in-memory turns carry earlier generated thinking."""
    directory = source.parent
    conversation_path = directory / "conversation.json"
    task_path = directory / "task.json"
    conversation = json.loads(conversation_path.read_text(encoding="utf-8-sig")) if conversation_path.exists() else []
    task = json.loads(task_path.read_text(encoding="utf-8-sig")) if task_path.exists() else {}
    turn_match = re.search(r"turn_(\d+)", source.name)
    turn_number = int(turn_match.group(1)) if turn_match else 1
    instructions_path = directory / "agent_instructions.md"
    images: list[dict] = []
    earlier_rounds = []
    for previous in range(1, turn_number):
        path = directory / f"turn_{previous:02d}.stream.jsonl"
        if turn_context is not None:
            previous_events = turn_context[path]
        elif path.exists():
            previous_events = read_events(path)
        else:
            continue
        earlier_rounds.append({"turn_file": path.name, "events": observed(previous_events, images)})
    next_action = None
    remaining = events[slot["row"]].get("message", {}).get("content", [])[slot["block"] + 1:]
    candidates = [remaining] + [e.get("message", {}).get("content", [])
                                for e in events[slot["row"] + 1:] if e.get("type") == "assistant"]
    for content in candidates:
        action = [b for b in content if isinstance(b, dict) and b.get("type") in ("tool_use", "text")]
        if action:
            next_action = action
            break
    runtime_context = {}
    for event in reversed(events[:slot["row"]]):
        if event.get("type") == "system" and event.get("subtype") == "init":
            runtime_context = {key: event[key] for key in
                               ("model", "claude_code_version", "tools", "skills", "output_style", "cwd", "sandbox_enabled")
                               if key in event}
            break
    payload = {
        "task_id": task.get("task_id", directory.name), "turn_file": source.name,
        "generation_type": "kimi_simulated_thinking",
        "depends_on_previous_thinking": turn_context is not None,
        "task": task,
        "agent_instructions": instructions_path.read_text(encoding="utf-8") if instructions_path.exists() else "",
        "original_runtime_context": runtime_context,
        "user_dialogue_before_this_turn": conversation[:2 * turn_number - 1],
        "earlier_turn_observations": earlier_rounds,
        "current_turn_observations": observed(events[:slot["row"]], images),
        "slots": [{"slot_id": slot["slot_id"], "source_line": slot["row"] + 1,
                   "original_thinking": thinking_metadata(events, slot),
                   "next_fixed_assistant_action": next_action}],
        "constraint": "只补写这个位置；工具动作之后的结果没有提供，不得预测或编造。",
    }
    # A block can occur after other blocks within the same assistant message.
    earlier_blocks = events[slot["row"]].get("message", {}).get("content", [])[:slot["block"]]
    if earlier_blocks:
        payload["same_message_earlier_blocks"] = visible_blocks(earlier_blocks, images)
    return payload, images


def parse_completion(text: str, task_id: str, turn_file: str, expected_ids: set[str]) -> dict[str, str]:
    """Reject malformed, missing, duplicate, or unexpected generated slots."""
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(text)
    if value.get("task_id") != task_id or value.get("turn_file") != turn_file:
        raise ValueError("Completion task_id or turn_file does not match input")
    if value.get("generation_type") != "kimi_simulated_thinking":
        raise ValueError("Completion is missing its simulation label")
    result: dict[str, str] = {}
    for item in value.get("slots", []):
        identifier = item.get("slot_id")
        reasoning = item.get("thinking")
        if identifier in result or identifier not in expected_ids:
            raise ValueError(f"Duplicate or unexpected slot: {identifier}")
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise ValueError(f"Missing or empty simulated explanation: {identifier}")
        result[identifier] = reasoning.strip()
    if set(result) != expected_ids:
        raise ValueError(f"Missing slots: {sorted(expected_ids - set(result))}")
    return result


def patch(events: list[dict], generated: dict[str, str], model: str) -> list[dict]:
    """Fill empty blocks and mark every new text as synthetic, dropping its old signature."""
    output = copy.deepcopy(events)
    expected = slots(events)
    if set(generated) != {s["slot_id"] for s in expected}:
        raise ValueError("Generated positions differ from empty source positions")
    for slot in expected:
        block = output[slot["row"]]["message"]["content"][slot["block"]]
        signature = block.pop("signature", "")
        block["thinking"] = generated[slot["slot_id"]]
        block["simulation"] = {
            "generation_type": "kimi_simulated_thinking", "generator_model": model,
            "is_original_reasoning": False, "source_line": slot["row"] + 1,
            "original_signature_sha256": hashlib.sha256(signature.encode()).hexdigest() if signature else None,
        }
    return output


def verify(source: list[dict], output: list[dict]) -> dict:
    """Check every generated position and compare all other content exactly."""
    if len(source) != len(output):
        raise ValueError("Source and output record counts differ")
    restored = copy.deepcopy(output)
    positions = slots(source)
    for slot in positions:
        block = restored[slot["row"]]["message"]["content"][slot["block"]]
        if not block.get("thinking") or block.get("simulation", {}).get("is_original_reasoning") is not False:
            raise ValueError(f"Unfilled or unlabelled slot: {slot['slot_id']}")
        original_block = source[slot["row"]]["message"]["content"][slot["block"]]
        unchanged_fields = {key: value for key, value in block.items()
                            if key not in ("thinking", "signature", "simulation")}
        original_fields = {key: value for key, value in original_block.items()
                           if key not in ("thinking", "signature", "simulation")}
        if unchanged_fields != original_fields or "signature" in block:
            raise ValueError(f"Unexpected block modification or stale signature: {slot['slot_id']}")
        restored[slot["row"]]["message"]["content"][slot["block"]] = copy.deepcopy(
            original_block)
    if restored != source:
        raise ValueError("Non-target content changed")
    return {"records": len(source), "filled_empty_blocks": len(positions),
            "remaining_empty_blocks": len(slots(output)), "other_content_unchanged": True}
