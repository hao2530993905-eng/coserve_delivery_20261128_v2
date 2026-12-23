"""Mask Gemini reason text into one JSONL per task, retaining exact text sizes and optional reference tokens."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from gemini_trajectory import MASKED_NAME, SCHEMA_VERSION, read_events, validate_raw

HERE = Path(__file__).resolve().parent


class TextCounter:
    """Count text with a named reference tokenizer, or retain character counts when unavailable."""

    def __init__(self, mode: str = "auto", encoding: str = "o200k_base"):
        self.encoding = None
        self.tokenizer = None
        if mode == "characters":
            return
        libraries = HERE / "runtime" / "tokenizer_libs"
        if libraries.is_dir() and str(libraries) not in sys.path:
            sys.path.insert(0, str(libraries))
        os.environ["TIKTOKEN_CACHE_DIR"] = str(HERE / "runtime" / "tokenizer_cache")
        try:
            import tiktoken
            self.encoding = tiktoken.get_encoding(encoding)
        except (ImportError, OSError, ValueError) as error:
            if mode == "tiktoken":
                raise ValueError(f"Reference tokenizer unavailable: {error}; install tiktoken or choose --tokenizer characters") from error
            print(f"Reference tokenizer unavailable; recording exact characters and words: {error}", flush=True)
        else:
            self.tokenizer = f"tiktoken:{encoding}"

    def count(self, text: str) -> dict:
        """Return length metadata without retaining the original reason text."""
        return {
            "masked": bool(text), "original_characters": len(text), "original_words": len(text.split()),
            "tokens": len(self.encoding.encode(text, disallowed_special=())) if self.encoding is not None else None,
            "token_count_kind": "reference_tokenizer" if self.encoding is not None else "characters_only",
            "tokenizer": self.tokenizer,
        }


def mask_task(source: Path, output: Path, counter: TextCounter, *, overwrite: bool = False) -> dict:
    """Validate an original Gemini task, mask only reason fields, verify preservation, and publish one JSONL."""
    original_bytes = source.read_bytes()
    raw = json.loads(original_bytes.decode("utf-8-sig"))
    validate_raw(raw, str(source))
    if raw["task_id"] != source.parent.name:
        raise ValueError(f"{source}: task_id must match its task folder name")
    if any(key in raw for key in ("type", "trajectory_format", "schema_version", "asset_directory", "reasoning_masking", "step_count")):
        raise ValueError(f"{source}: reserved masking fields already exist; use the original raw_trajectory.json")
    target_directory = output / raw["task_id"]
    target = target_directory / MASKED_NAME
    if target_directory.exists():
        if any(path.name != MASKED_NAME for path in target_directory.iterdir()):
            raise ValueError(f"{target_directory}: expected only {MASKED_NAME}; refusing to replace unrelated files")
        if target.exists() and not overwrite:
            raise ValueError(f"Output already exists: {target}; use --overwrite to regenerate masking")
    header = {key: copy.deepcopy(value) for key, value in raw.items() if key != "steps"}
    header.update({
        "type": "gemini_task", "trajectory_format": "gemini", "schema_version": SCHEMA_VERSION,
        "step_count": len(raw["steps"]),
        "asset_directory": str((source.parent / "images").resolve()),
        "reasoning_masking": {"source_file": source.name, "source_sha256": hashlib.sha256(original_bytes).hexdigest(),
                              "tokenizer": counter.tokenizer, "token_count_is_native_gemini": False},
    })
    events = [header]
    total_tokens = 0
    masked = 0
    for step in raw["steps"]:
        if any(key in step for key in ("type", "reasoning_metadata", "simulation")):
            raise ValueError(f"{source}:step {step['step']}: reserved masking fields already exist")
        event = copy.deepcopy(step)
        lengths = counter.count(step["reasoning_content"])
        event.update({"type": "gemini_step", "reasoning_content": "", "reasoning_metadata": lengths})
        events.append(event)
        masked += lengths["masked"]
        total_tokens += lengths["tokens"] or 0
        restored = {key: value for key, value in event.items() if key not in ("type", "reasoning_metadata")}
        restored["reasoning_content"] = step["reasoning_content"]
        if restored != step:
            raise ValueError(f"{source}:step {step['step']}: non-reasoning fields changed")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".mask-{raw['task_id']}-", dir=output) as temporary:
        staged = Path(temporary) / MASKED_NAME
        staged.write_text("".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events), encoding="utf-8")
        checked = read_events(staged)
        if checked != events or any(event["reasoning_content"] for event in checked[1:]):
            raise ValueError(f"{source}: masking verification failed")
        if source.read_bytes() != original_bytes:
            raise ValueError(f"{source}: original source changed during masking")
        target_directory.mkdir(exist_ok=True)
        if overwrite:
            staged.replace(target)
        else:
            staged.rename(target)
    return {"task_id": raw["task_id"], "steps": len(raw["steps"]), "masked_reasons": masked,
            "reference_tokens": total_tokens if counter.tokenizer else None, "output": str(target)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Gemini_tasks, one task folder, or raw_trajectory.json")
    parser.add_argument("--output", type=Path, help="Default: sibling folder Gemini_tasks_without_reasoning")
    parser.add_argument("--task", action="append", help="Task folder name; repeat for multiple tasks")
    parser.add_argument("--task-pattern", default="*", help="Task folder glob")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tokenizer", choices=("auto", "tiktoken", "characters"), default="auto")
    parser.add_argument("--encoding", default="o200k_base", help="Reference tiktoken encoding; not Gemini billing tokens")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing masked JSONL files")
    args = parser.parse_args()
    selected = args.input.resolve()
    if selected.is_file():
        if selected.name != "raw_trajectory.json":
            raise ValueError("Masking input file must be named raw_trajectory.json")
        root, sources = selected.parent.parent, [selected]
    elif (selected / "raw_trajectory.json").is_file():
        root, sources = selected.parent, [selected / "raw_trajectory.json"]
    elif selected.is_dir():
        root = selected
        if args.task:
            if any(Path(name).name != name or name in (".", "..") for name in args.task):
                raise ValueError("--task must be a task directory name")
            sources = [root / name / "raw_trajectory.json" for name in args.task]
        else:
            sources = sorted(root.glob(args.task_pattern + "/raw_trajectory.json"))
    else:
        raise ValueError(f"Input does not exist: {selected}")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        sources = sources[:args.limit]
    if not sources:
        raise ValueError(f"No Gemini raw_trajectory.json tasks selected in {selected}")
    output = (args.output or root.with_name(root.name + "_without_reasoning")).resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("Output must be a separate sibling or independent folder, outside original Gemini_tasks")
    counter = TextCounter(args.tokenizer, args.encoding)
    print(json.dumps({"tasks": len(sources), "output": str(output), "tokenizer": counter.tokenizer,
                      "token_count_is_native_gemini": False}, ensure_ascii=False), flush=True)
    failures = 0
    for source in sources:
        try:
            result = mask_task(source, output, counter, overwrite=args.overwrite)
        except (ValueError, OSError) as error:
            failures += 1
            print(f"FAILED {source.parent.name}: {error}", flush=True)
        else:
            print(json.dumps(result, ensure_ascii=False), flush=True)
    print(f"Masked {len(sources) - failures}/{len(sources)} tasks; failed {failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
