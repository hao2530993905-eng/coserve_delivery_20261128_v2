"""Annotate Opus 5.5 ms-swift trajectories using an OpenAI-compatible GPT endpoint."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import copy
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

from openai_connection import OpenAICallError, OpenAIConnection, usage_total
from opus55_trajectory import (GENERATION_TYPE, ImageStore, SampleRef, digest, identify_opus55,
                               iter_rows, parse_completion, request_for_slot, set_thinking,
                               slots, validate, verify)

HERE = Path(__file__).resolve().parent
LOCAL_TIME = timezone(timedelta(hours=8))


def now() -> str:
    return datetime.now(LOCAL_TIME).isoformat()


def log(message: str) -> None:
    print(f"[{datetime.now(LOCAL_TIME):%H:%M:%S}] {message}", flush=True)


def encoded(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def atomic_json(path: Path, value: object, *, pretty: bool = False, newline: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        data = ((json.dumps(value, ensure_ascii=False, indent=2) + "\n").replace("\n", newline).encode("utf-8")
                if pretty else encoded(value))
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def select_samples(args, images: ImageStore) -> tuple[list[SampleRef], dict]:
    refs, preview = [], []
    wanted = set(args.task or [])
    found = set()
    counts = {"scanned_rows": 0, "non_opus_rows_skipped": 0, "tasks": 0,
              "summary_positions": 0, "missing_positions": 0, "selected_positions": 0,
              "imageless_rows_detected_by_tool_ids": 0, "required_unique_images": 0}
    required_images = set()
    for line, offset, raw, record in iter_rows(args.input):
        counts["scanned_rows"] += 1
        evidence = identify_opus55(record)
        if not evidence:
            counts["non_opus_rows_skipped"] += 1
            continue
        identifier = record.get("id", "")
        if wanted and identifier not in wanted:
            continue
        if args.task_pattern and not fnmatch(identifier, args.task_pattern):
            continue
        if any(fnmatch(identifier, pattern) for pattern in args.exclude_task_pattern):
            continue
        validate(record)
        positions = slots(record, args.target)
        found.add(identifier)
        refs.append(SampleRef(args.input, line, offset, len(raw), digest(raw), identifier, evidence))
        counts["tasks"] += 1
        all_positions = slots(record)
        counts["summary_positions"] += sum(item["source_kind"] == "summary" for item in all_positions)
        counts["missing_positions"] += sum(item["source_kind"] == "missing" for item in all_positions)
        counts["selected_positions"] += len(positions)
        counts["imageless_rows_detected_by_tool_ids"] += evidence.startswith("imageless_")
        if positions:
            last_index = positions[-1]["message_index"]
            marker_count = sum((m.get("content") or "").count("<image>") for m in record["messages"][:last_index])
            required_images.update(record.get("images", [])[:marker_count])
        if len(preview) < 10:
            preview.append({"task_id": identifier, "source_line": line, "positions": len(positions),
                            "detection": evidence})
        if args.limit and len(refs) >= args.limit:
            break
    if wanted - found and not args.limit:
        raise ValueError(f"Requested Opus 5.5 task IDs not found: {sorted(wanted - found)}")
    if not refs:
        raise ValueError("No matching Opus 5.5 samples; use the train2 single-turn file and check task selectors")
    for path in sorted(required_images):
        images.require(path)
    counts["required_unique_images"] = len(required_images)
    return refs, {**counts, "target": args.target, "sample_preview": preview,
                  "planned_successful_api_calls_without_cache": counts["selected_positions"],
                  "workers": args.workers, "worker_scope": "tasks",
                  "depends_on_previous_thinking": args.depend_on_previous_thinking,
                  "images_root": str(images.root), "images_tar": str(images.archive) if images.archive else None,
                  "output": str(args.output), "generation_type": GENERATION_TYPE}


def generate_position(ref: SampleRef, context: dict, slot: dict, connection: OpenAIConnection,
                      prompt: str, images: ImageStore, args, checkpoint: Path) -> dict:
    payload, paths = request_for_slot(context, slot, depends_on_previous=args.depend_on_previous_thinking)
    if connection.max_output_tokens:
        payload["generation_limits"] = {"max_output_tokens": connection.max_output_tokens,
                                        "scope": "visible_JSON_and_provider_reasoning_tokens"}
    wire = encoded(payload)
    if args.max_context_characters and len(wire.decode("utf-8")) > args.max_context_characters:
        raise ValueError(f"{slot['slot_id']} exceeds --max-context-characters; no context is truncated")
    image_blocks, image_metadata = images.content(paths)
    input_hash = digest(wire + encoded(image_metadata))
    if not args.no_resume and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("input_sha256") == input_hash:
            # Validate cached output as strictly as a new response.
            parse_completion(json.dumps(saved["completion"]), ref.task_id, slot["slot_id"])
            return {**saved, "reused_checkpoint": True}
    content = [{"type": "text", "text": wire.decode("utf-8")}, *image_blocks]
    attempts = []
    started = now()
    for attempt in range(1, args.retries + 2):
        result = None
        try:
            result = connection.call(prompt, content)
            thinking = parse_completion(result["text"], ref.task_id, slot["slot_id"])
        except (OpenAICallError, ValueError) as error:
            usage = error.usage if isinstance(error, OpenAICallError) else result.get("usage") if result else None
            attempts.append({"attempt": attempt, "status": "failed", "usage": usage, "error": str(error)})
            retryable = not isinstance(error, OpenAICallError) or error.retryable
            if attempt > args.retries or not retryable:
                raise RuntimeError(f"{ref.task_id}/{slot['slot_id']}: {error}") from None
            log(f"Retry {ref.task_id}/{slot['slot_id']}: {str(error)[:180]}")
            time.sleep(min(2 ** attempt, 8))
            continue
        attempts.append({"attempt": attempt, "status": "success", "usage": result.get("usage")})
        completion = {"task_id": ref.task_id, "slot_id": slot["slot_id"],
                      "generation_type": GENERATION_TYPE, "is_original_reasoning": False, "thinking": thinking}
        record = {**slot, "input_sha256": input_hash, "context_sha256": digest(wire),
                  "visible_message_count": len(payload["visible_messages"]),
                  "original_summary": payload["slot"]["original_summary"],
                  "completion": completion, "image_inputs": image_metadata,
                  "response_model": result.get("response_model"), "response_id": result.get("response_id"),
                  "attempts": attempts, "usage": usage_total(attempts),
                  "started_at": started, "completed_at": now(), "reused_checkpoint": False}
        atomic_json(checkpoint, record)
        return record
    raise AssertionError("Unreachable generation state")


def process_sample(ref: SampleRef, connection: OpenAIConnection, prompt: str, images: ImageStore, args) -> Path:
    source = ref.read()
    positions = slots(source, args.target)
    fingerprint = digest(encoded({"source_sha256": ref.sha256, "prompt": prompt, "settings": connection.settings(),
                                  "target": args.target, "dependent": args.depend_on_previous_thinking,
                                  "schema_version": 3, "generation_type": GENERATION_TYPE}))
    run_key = fingerprint[:20] + ("_" + uuid.uuid4().hex[:8] if args.no_resume else "")
    checkpoint_root = args.output / ".checkpoints" / ref.key / run_key
    context = copy.deepcopy(source)
    records = []
    started = now()
    for number, slot in enumerate(positions, 1):
        record = generate_position(ref, context if args.depend_on_previous_thinking else source,
                                   slot, connection, prompt, images, args,
                                   checkpoint_root / f"{slot['slot_id']}.json")
        records.append(record)
        set_thinking(context, slot, record["completion"]["thinking"])
        status = "cached" if record["reused_checkpoint"] else "generated"
        log(f"[{number}/{len(positions)}] {ref.key}/{slot['slot_id']} {status}")
    checks = verify(source, context, positions)
    ref.read()  # Re-check the source bytes before publishing a complete row.
    data = (json.dumps(context, ensure_ascii=False) + "\n").encode("utf-8")
    verify(source, json.loads(data), positions)
    target_parent = args.output / "tasks" / ref.key
    # Image input hashes must participate in the final output identity too.
    output_key = digest(encoded({"fingerprint": fingerprint,
                                 "inputs": [item["input_sha256"] for item in records]}))[:20]
    target = target_parent / (output_key + ("_" + uuid.uuid4().hex[:8] if args.no_resume else ""))
    metadata = {"task_id": ref.task_id, "source_file": str(ref.source), "source_line": ref.line,
                "source_sha256": ref.sha256, "source_model_detection": ref.detection,
                "output_sha256": digest(data), "generation_type": GENERATION_TYPE,
                "is_original_reasoning": False, "fingerprint": fingerprint, "target": args.target,
                "context_policy": "prefix_plus_current_summary_and_fixed_action",
                "depends_on_previous_thinking": args.depend_on_previous_thinking,
                "generator": connection.settings(), "system_prompt": prompt,
                "started_at": started, "completed_at": now(), "verification": checks,
                "positions": records,
                "usage": usage_total([attempt for item in records for attempt in item["attempts"]]),
                "usage_scope": "all_generation_attempts_for_these_annotations_including_reused_checkpoints",
                "image_path_base": str(images.root)}
    target_parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if (target / "sample.jsonl").read_bytes() != data:
            raise ValueError(f"Existing completed output has different content: {target}; use --no-resume")
        existing = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        if existing.get("fingerprint") != fingerprint or existing.get("output_sha256") != digest(data):
            raise ValueError(f"Existing metadata does not match output: {target}")
        return target
    with tempfile.TemporaryDirectory(prefix=".complete-", dir=target_parent) as temporary:
        staging = Path(temporary)
        (staging / "sample.jsonl").write_bytes(data)
        (staging / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(target)
    return target


def process_samples(refs: list[SampleRef], connection: OpenAIConnection, prompt: str,
                    images: ImageStore, args) -> tuple[dict, dict]:
    """Bound both active tasks and queued rows; a worker processes each task's slots in order."""
    saved, failures = {}, {}
    iterator = iter(refs)
    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="opus55") as pool:
        pending = {}

        def fill():
            while len(pending) < args.workers:
                ref = next(iterator, None)
                if ref is None:
                    return
                pending[pool.submit(process_sample, ref, connection, prompt, images, args)] = ref

        fill()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                ref = pending.pop(future)
                try:
                    saved[ref.key] = future.result()
                    log(f"Saved complete sample: {saved[ref.key]}")
                except Exception as error:
                    failures[ref.key] = str(error)
                    log(f"FAILED {ref.key}: {error}")
            fill()
    return saved, failures


def export_selected(refs: list[SampleRef], saved: dict, args) -> Path:
    """Export only the current selection, in source order, after every sample succeeds."""
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "opus55_with_thinking.jsonl"
    with tempfile.NamedTemporaryFile(prefix=".merged-", dir=args.output, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for ref in refs:
                ref.read()
                stream.write((saved[ref.key] / "sample.jsonl").read_bytes())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="ms-swift JSONL, or one extracted JSON row")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", action="append", help="Select an id; repeat for multiple ids")
    selection.add_argument("--task-pattern", help="Task id glob")
    selection.add_argument("--all", action="store_true", help="Select all Opus rows, skipping other models")
    parser.add_argument("--exclude-task-pattern", action="append", default=[])
    parser.add_argument("--limit", type=int, help="Limit whole trajectories, not slots")
    parser.add_argument("--target", choices=("all", "summaries", "missing"), default="all")
    parser.add_argument("--output", type=Path, default=HERE.parent / "opus55-gpt-thinking")
    parser.add_argument("--prompt", type=Path, default=HERE / "simulation_prompt_opus55.txt")
    parser.add_argument("--env-file", type=Path, default=HERE / "opus55.env")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--images-root", type=Path, help="Package directory containing images/")
    parser.add_argument("--images-tar", type=Path, help="Uncompressed images.tar, read without extraction")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent whole trajectories")
    dependency = parser.add_mutually_exclusive_group()
    dependency.add_argument("--depend-on-previous-thinking", dest="depend_on_previous_thinking", action="store_true")
    dependency.add_argument("--independent-thinking", dest="depend_on_previous_thinking", action="store_false")
    parser.set_defaults(depend_on_previous_thinking=True)
    parser.add_argument("--no-resume", action="store_true", help="Regenerate in a separate run directory")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-output-tokens", type=int, default=None,
                        help="Optional client output-token cap; omitted by default; 0 also disables it")
    parser.add_argument("--max-context-characters", type=int, default=0, help="Optional hard character guard; 0 disables; never truncates")
    parser.add_argument("--retries", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate selection/assets and count API positions; no API or output")
    mode.add_argument("--preview", action="store_true", help="Write the first selected slot's actual context per sample; no API")
    args = parser.parse_args(argv)
    if (args.workers < 1 or args.timeout < 1 or args.retries < 0 or args.max_context_characters < 0
            or (args.max_output_tokens is not None and args.max_output_tokens < 0)):
        parser.error("Require positive workers/timeout and nonnegative output tokens/retries/context guard")
    args.max_output_tokens = args.max_output_tokens or None
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    if not args.input.is_file() or args.input.suffix.lower() not in (".jsonl", ".json"):
        parser.error("--input must be a JSONL file or a single-row JSON file")
    if args.input.suffix.lower() == ".jsonl" and not (args.task or args.task_pattern or args.all):
        parser.error("Select --task, --task-pattern, or --all for JSONL input")
    # An output directory beside the source is allowed; source/asset filenames cannot be overwritten.
    if args.output == args.input.parent or args.output in args.input.parents or args.output.is_file():
        parser.error("--output must be a separate results directory")
    image_root = (args.images_root or args.input.parent).resolve()
    image_tar = args.images_tar or image_root / "images.tar"
    images = ImageStore(image_root, image_tar.resolve())
    refs, plan = select_samples(args, images)
    log(json.dumps(plan, ensure_ascii=False))
    if args.dry_run:
        return 0
    prompt = args.prompt.read_text(encoding="utf-8-sig")
    if args.preview:
        for ref in refs:
            record = ref.read()
            positions = slots(record, args.target)
            if not positions:
                continue
            payload, paths = request_for_slot(record, positions[0], depends_on_previous=args.depend_on_previous_thinking)
            if args.max_output_tokens:
                payload["generation_limits"] = {"max_output_tokens": args.max_output_tokens,
                                                "scope": "visible_JSON_and_provider_reasoning_tokens"}
            target = args.output / "previews" / f"{ref.key}.json"
            atomic_json(target, {"source_file": str(ref.source), "source_line": ref.line,
                                 "system_prompt": prompt, "payload": payload,
                                 "image_paths_attached_during_generation": paths}, pretty=True)
            log(f"Preview (no API): {target}")
        return 0
    connection = OpenAIConnection.from_env(args.env_file, model=args.model, base_url=args.base_url,
                                          timeout=args.timeout, max_output_tokens=args.max_output_tokens)
    saved, failures = process_samples(refs, connection, prompt, images, args)
    report = {"completed_at": now(), "source_file": str(args.input), "plan": plan,
              "successful_samples": {key: str(path) for key, path in saved.items()}, "failures": failures}
    if failures:
        atomic_json(args.output / "last_run.json", report)
        log(f"Completed {len(saved)}/{len(refs)}; rerun the same command to resume checkpoints. Merged export was not updated.")
        return 1
    merged = export_selected(refs, saved, args)
    if args.input.suffix.lower() == ".json":
        single = merged.with_suffix(".json")
        newline = "\r\n" if b"\r\n" in args.input.read_bytes() else "\n"
        atomic_json(single, json.loads(merged.read_bytes()), pretty=True, newline=newline)
        report["single_output"] = str(single)
        log(f"Single JSON: {single}")
    atomic_json(args.output / "last_run.json", {**report, "merged_output": str(merged)})
    log(f"Completed {len(saved)}/{len(refs)}; training JSONL: {merged}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
