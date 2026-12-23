"""Parse masked Gemini step records, expose causal prefixes and preserve native actions and observations."""
from __future__ import annotations

import base64
import copy
import json
import mimetypes
from pathlib import Path, PurePosixPath

from trajectory import read_jsonl

MASKED_NAME = "raw_trajectory_without_reasoning.jsonl"
SCHEMA_VERSION = 1


def validate_step(step: dict, location: str) -> None:
    """Validate the original Gemini step fields used by masking and reconstruction."""
    if not isinstance(step, dict):
        raise ValueError(f"{location}: expected a Gemini step object")
    identifier = step.get("step")
    if type(identifier) not in (int, str):
        raise ValueError(f"{location}: step must be an integer or string")
    for key in ("reasoning_content", "content"):
        if not isinstance(step.get(key), str):
            raise ValueError(f"{location}: {key} must be a string")
    for key in ("tool_calls", "tool_results", "step_images"):
        if not isinstance(step.get(key), list):
            raise ValueError(f"{location}: {key} must be an array")
    if type(step.get("is_final")) is not bool or type(step.get("has_error")) is not bool:
        raise ValueError(f"{location}: is_final and has_error must be booleans")
    for call in step["tool_calls"]:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict) or not isinstance(call.get("id"), str):
            raise ValueError(f"{location}: invalid tool call")
    for result in step["tool_results"]:
        if not isinstance(result, dict) or not isinstance(result.get("tool_use_id"), str):
            raise ValueError(f"{location}: invalid tool result")


def validate_raw(value: dict, location: str) -> None:
    """Require an original Gemini raw trajectory, including unique ordered step identifiers."""
    if not isinstance(value, dict) or not isinstance(value.get("task_id"), str) or not isinstance(value.get("steps"), list):
        raise ValueError(f"{location}: expected Gemini raw_trajectory.json with task_id and steps")
    for key in ("system_prompt", "castudio_context", "user_prompt"):
        if not isinstance(value.get(key), str):
            raise ValueError(f"{location}: missing Gemini field {key}")
    if not value["steps"]:
        raise ValueError(f"{location}: Gemini trajectory has no steps")
    identifiers = set()
    for number, step in enumerate(value["steps"], 1):
        validate_step(step, f"{location}:step {number}")
        key = (type(step["step"]), step["step"])
        if key in identifiers:
            raise ValueError(f"{location}: duplicate step identifier {step['step']}")
        identifiers.add(key)


def task_files(directory: Path) -> list[Path]:
    """Select the masked Gemini JSONL and explain raw or mismatched inputs."""
    path = directory / MASKED_NAME
    if not path.is_file():
        if (directory / "raw_trajectory.json").is_file():
            raise ValueError(f"--format gemini: {directory} contains unmasked raw_trajectory.json; run mask_gemini.ps1 first")
        raise ValueError(f"--format gemini: {directory} has no {MASKED_NAME}; check --format")
    return [path]


def read_events(path: Path) -> list[dict]:
    """Reject wrong schemas, unmasked reason text, invalid counts and duplicate Gemini steps."""
    events = read_jsonl(path)
    if (not events or events[0].get("type") != "gemini_task"
            or events[0].get("trajectory_format") != "gemini"
            or events[0].get("schema_version") != SCHEMA_VERSION):
        raise ValueError(f"--format gemini: {path} is not a masked Gemini JSONL; check --format or run mask_gemini.ps1")
    header = events[0]
    validate_raw({**header, "steps": events[1:]}, str(path))
    if header.get("step_count") != len(events) - 1:
        raise ValueError(f"--format gemini: {path} step_count does not match its records")
    for number, event in enumerate(events[1:], 2):
        lengths = event.get("reasoning_metadata")
        if event.get("type") != "gemini_step" or not isinstance(lengths, dict):
            raise ValueError(f"--format gemini: {path}:{number} is not a masked Gemini step")
        if type(lengths.get("original_characters")) is not int or lengths["original_characters"] < 0:
            raise ValueError(f"--format gemini: {path}:{number} has no valid original character count")
        tokens = lengths.get("tokens")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError(f"--format gemini: {path}:{number} has invalid token count")
        if type(lengths.get("masked")) is not bool or lengths["masked"] != (lengths["original_characters"] > 0):
            raise ValueError(f"--format gemini: {path}:{number} has inconsistent masking metadata")
        if event["reasoning_content"] and event.get("simulation", {}).get("is_original_reasoning") is not False:
            raise ValueError(f"--format gemini: {path}:{number} still contains original reasoning; mask it before generation")
    return events


def image_path(source: Path, header: dict, original: str) -> Path:
    """Resolve exported image names against the original local task's images directory."""
    if not isinstance(original, str) or not isinstance(header.get("asset_directory"), str):
        raise ValueError(f"{source}: missing Gemini image path or asset_directory")
    name = PurePosixPath(original.replace("\\", "/")).name
    path = (source.parent / header["asset_directory"] / name).resolve()
    if not path.is_file():
        raise ValueError(f"Gemini image is missing: {path}")
    return path


def snapshot_files(directory: Path) -> dict[str, Path]:
    """Fingerprint the masked JSONL and referenced local images without reading unmasked reason text."""
    source = task_files(directory)[0]
    events = read_events(source)
    files = {source.name: source}
    for original in events[0].get("images", []):
        path = image_path(source, events[0], original)
        files["images/" + path.name] = path
    return files


def task_metadata(directory: Path, events: dict[Path, list[dict]]) -> dict:
    """Return task-level data from the masked header only."""
    header = next(iter(events.values()))[0]
    return {key: header[key] for key in ("task_id", "difficulty", "needs_multi_turn", "task_source", "user_prompt")
            if key in header}


def slots(events: list[dict]) -> list[dict]:
    """Locate originally nonempty reason fields that were masked and remain unfilled."""
    return [{"slot_id": f"line_{row + 1}_reasoning_content", "row": row, "block": 0,
             "trajectory_format": "gemini", "step_id": event["step"]}
            for row, event in enumerate(events[1:], 1)
            if event["reasoning_metadata"]["masked"] and not event["reasoning_content"]]


def set_thinking(events: list[dict], slot: dict, text: str) -> None:
    """Carry a successful Gemini reason into later in-memory step contexts."""
    events[slot["row"]]["reasoning_content"] = text


def request_for_slot(source: Path, events: list[dict], slot: dict, *,
                     turn_context: dict[Path, list[dict]] | None = None) -> tuple[dict, list[dict]]:
    """Expose completed prior steps and the current action, excluding its outcome, errors and screenshots."""
    header = events[0]
    current = events[slot["row"]]
    images = []
    image_ids = {}

    def image_reference(original: str) -> dict:
        path = image_path(source, header, original)
        key = str(path)
        if key not in image_ids:
            media_type = mimetypes.guess_type(path.name)[0]
            if media_type not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
                raise ValueError(f"Unsupported Gemini image type: {path}")
            identifier = f"image_{len(images) + 1}"
            image_ids[key] = identifier
            images.append({"image_id": identifier, "block": {"type": "image", "source": {
                "type": "base64", "media_type": media_type,
                "data": base64.b64encode(path.read_bytes()).decode("ascii")}}})
        return {"type": "image_reference", "image_id": image_ids[key], "source_path": original}

    history = []
    for row, event in enumerate(events[1:slot["row"]], 2):
        results = copy.deepcopy(event["tool_results"])
        for result in results:
            result["images"] = [image_reference(original) for original in result.get("images", [])]
        visible = {"source_line": row, "step_id": event["step"], "content": event["content"],
                   "tool_calls": copy.deepcopy(event["tool_calls"]), "tool_results": results,
                   "step_images": [image_reference(original) for original in event["step_images"]],
                   "has_error": event["has_error"]}
        if event["reasoning_content"]:
            visible["provided_thinking"] = event["reasoning_content"]
        history.append(visible)
    lengths = current["reasoning_metadata"]
    payload = {
        "task_id": header["task_id"], "turn_file": source.name, "trajectory_format": "gemini",
        "generation_type": "kimi_simulated_thinking", "depends_on_previous_thinking": turn_context is not None,
        "task": {"task_id": header["task_id"], "prompt": header["user_prompt"]},
        "agent_instructions": header["system_prompt"],
        "original_runtime_context": {"workspace": header.get("workspace"), "tools": header.get("tools", []),
                                     "castudio_context": header["castudio_context"]},
        "user_dialogue_before_this_turn": [{"role": "user", "content": header["user_prompt"]}],
        "earlier_turn_observations": [], "current_turn_observations": history,
        "slots": [{"slot_id": slot["slot_id"], "source_line": slot["row"] + 1, "step_id": current["step"],
                   "original_thinking": {"estimated_tokens": lengths["tokens"],
                       "token_count_kind": lengths["token_count_kind"], "tokenizer": lengths.get("tokenizer"),
                       "token_count_scope": "thinking_block", "original_characters": lengths["original_characters"],
                       "original_words": lengths.get("original_words"), "thinking_duration_ms": None},
                   "next_fixed_assistant_action": {"content": current["content"],
                       "tool_calls": copy.deepcopy(current["tool_calls"]), "is_final": current["is_final"]}}],
        "constraint": "只补写当前 reasoning_content；当前步骤的工具结果、截图和错误标记尚不可见，不得预知。",
    }
    return payload, images


def patch(events: list[dict], generated: dict[str, str], model: str) -> list[dict]:
    """Fill only masked Gemini reason fields and identify the generated source."""
    positions = slots(events)
    if set(generated) != {slot["slot_id"] for slot in positions}:
        raise ValueError("Generated Gemini positions differ from masked source positions")
    output = copy.deepcopy(events)
    for slot in positions:
        event = output[slot["row"]]
        event["reasoning_content"] = generated[slot["slot_id"]]
        event["simulation"] = {"generation_type": "kimi_simulated_thinking", "generator_model": model,
                               "is_original_reasoning": False, "source_line": slot["row"] + 1}
    return output


def verify(source: list[dict], output: list[dict]) -> dict:
    """Require every masked reason to be filled and every action, observation and count to remain intact."""
    if len(source) != len(output):
        raise ValueError("Gemini source and output record counts differ")
    restored = copy.deepcopy(output)
    positions = slots(source)
    for slot in positions:
        event = restored[slot["row"]]
        if not event.get("reasoning_content") or event.get("simulation", {}).get("is_original_reasoning") is not False:
            raise ValueError(f"Unfilled or unlabelled Gemini reason: {slot['slot_id']}")
        unchanged = {key: value for key, value in event.items() if key not in ("reasoning_content", "simulation")}
        original = {key: value for key, value in source[slot["row"]].items()
                    if key not in ("reasoning_content", "simulation")}
        if unchanged != original:
            raise ValueError(f"Gemini non-target content changed at {slot['slot_id']}")
        restored[slot["row"]] = copy.deepcopy(source[slot["row"]])
    if restored != source:
        raise ValueError("Gemini non-target content changed")
    return {"records": len(source), "filled_empty_blocks": len(positions),
            "remaining_empty_blocks": len(slots(output)), "other_content_unchanged": True}
