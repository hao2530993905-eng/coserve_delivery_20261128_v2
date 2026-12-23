"""Export original Gemini reasoning in the same task/step JSONL layout as the masked comparison set."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from gemini_trajectory import MASKED_NAME, read_events, validate_raw
from trajectory import read_jsonl

REFERENCE_NAME = "raw_trajectory_with_reasoning.jsonl"


def export_reference(source: Path, masked: Path, output: Path, *, overwrite: bool = False) -> dict:
    """Restore source reason text into a matching masked template and publish one verified task file."""
    original_bytes = source.read_bytes()
    raw = json.loads(original_bytes.decode("utf-8-sig"))
    validate_raw(raw, str(source))
    masked_bytes = masked.read_bytes()
    template = read_events(masked)
    header = template[0]
    if raw["task_id"] != source.parent.name or header["task_id"] != raw["task_id"]:
        raise ValueError(f"Task identifiers disagree between {source} and {masked}")
    if header.get("reasoning_masking", {}).get("source_sha256") != hashlib.sha256(original_bytes).hexdigest():
        raise ValueError(f"{source}: original file differs from the masked template's source hash; regenerate masking first")
    if len(template) - 1 != len(raw["steps"]):
        raise ValueError(f"{masked}: step count differs from original Gemini data")
    reference = copy.deepcopy(template)
    reference[0]["reasoning_masking"]["content_state"] = "original"
    nonempty = 0
    for event, original in zip(reference[1:], raw["steps"]):
        if event["reasoning_content"]:
            raise ValueError(f"{masked}: expected an unfilled masked template")
        if type(event["step"]) is not type(original["step"]) or event["step"] != original["step"]:
            raise ValueError(f"{masked}: step order differs from original Gemini data")
        event["reasoning_content"] = original["reasoning_content"]
        event["reasoning_metadata"]["masked"] = False
        restored = {key: value for key, value in event.items() if key not in ("type", "reasoning_metadata")}
        if restored != original:
            raise ValueError(f"{masked}: step {event['step']} differs from original Gemini data")
        if event["reasoning_metadata"]["original_characters"] != len(original["reasoning_content"]):
            raise ValueError(f"{masked}: step {event['step']} has incorrect original character count")
        nonempty += bool(original["reasoning_content"])
    target_directory = output / raw["task_id"]
    target = target_directory / REFERENCE_NAME
    if target_directory.exists():
        if any(path.name != REFERENCE_NAME for path in target_directory.iterdir()):
            raise ValueError(f"{target_directory}: refusing to replace unrelated files")
        if target.exists() and not overwrite:
            raise ValueError(f"Output already exists: {target}; use --overwrite to regenerate")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".reference-{raw['task_id']}-", dir=output) as temporary:
        staged = Path(temporary) / REFERENCE_NAME
        staged.write_text("".join(json.dumps(event, ensure_ascii=False) + "\n" for event in reference), encoding="utf-8")
        if read_jsonl(staged) != reference:
            raise ValueError(f"{source}: reference JSONL serialization failed verification")
        if source.read_bytes() != original_bytes or masked.read_bytes() != masked_bytes:
            raise ValueError(f"{source}: comparison inputs changed during export")
        target_directory.mkdir(exist_ok=True)
        if overwrite:
            staged.replace(target)
        else:
            staged.rename(target)
    return {"task_id": raw["task_id"], "steps": len(raw["steps"]),
            "original_reasoning_steps": nonempty, "output": str(target)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Original Gemini_tasks directory")
    parser.add_argument("--masked-input", type=Path, help="Default: sibling Gemini_tasks_without_reasoning")
    parser.add_argument("--output", type=Path, help="Default: sibling Gemini_tasks_with_reasoning")
    parser.add_argument("--task-pattern", default="*", help="Task directory glob")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root = args.input.resolve()
    masked_root = (args.masked_input or root.with_name(root.name + "_without_reasoning")).resolve()
    output = (args.output or root.with_name(root.name + "_with_reasoning")).resolve()
    if not root.is_dir() or not masked_root.is_dir():
        raise ValueError("Both original and masked input directories must exist")
    for source_root in (root, masked_root):
        if output == source_root or source_root in output.parents or output in source_root.parents:
            raise ValueError("Reference output must be separate from both comparison inputs")
    templates = sorted(masked_root.glob(args.task_pattern + "/" + MASKED_NAME))
    if not templates:
        raise ValueError(f"No masked Gemini tasks found in {masked_root}")
    failures = 0
    total_steps = 0
    total_reasons = 0
    for masked in templates:
        try:
            result = export_reference(root / masked.parent.name / "raw_trajectory.json", masked, output,
                                      overwrite=args.overwrite)
        except (ValueError, OSError) as error:
            failures += 1
            print(f"FAILED {masked.parent.name}: {error}", flush=True)
        else:
            total_steps += result["steps"]
            total_reasons += result["original_reasoning_steps"]
            print(json.dumps(result, ensure_ascii=False), flush=True)
    print(json.dumps({"exported_tasks": len(templates) - failures, "failed_tasks": failures,
                      "steps": total_steps, "original_reasoning_steps": total_reasons,
                      "output": str(output)}, ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
