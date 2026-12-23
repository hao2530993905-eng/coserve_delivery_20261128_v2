"""Simulate missing thinking and save only fully completed, numbered tasks."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
import copy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatch
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from threading import current_thread
import time

from connection import CallError, Connection, read_env
from formats import contains_trajectory, get_format
from gemini_trajectory import MASKED_NAME
from storage import publish_task
from token_usage import model_token_usage, sum_token_usage
from trajectory import patch, parse_completion, read_events, request_for_slot, sha256, slots, verify

HERE = Path(__file__).resolve().parent
LOCAL_TIME = timezone(timedelta(hours=8))
TURN_NAME = re.compile(r"turn_\d+\.stream\.jsonl")


def now() -> str:
    """Return a timestamp in the user's Asia/Shanghai timezone."""
    return datetime.now(LOCAL_TIME).isoformat()


def log(message: str) -> None:
    print(f"[{datetime.now(LOCAL_TIME).strftime('%H:%M:%S')}] {message}", flush=True)


def task_turns(directory: Path, data_format: str = "claude") -> list[Path]:
    """Require a complete set of source files for the explicitly selected format."""
    return get_format(data_format).task_files(directory)


def select_tasks(args: argparse.Namespace) -> list[Path]:
    """Select task directories; a single turn file selects its entire task."""
    source = args.input.resolve()
    if source.is_file():
        valid = source.name == MASKED_NAME if args.data_format == "gemini" else bool(TURN_NAME.fullmatch(source.name))
        if not valid:
            expected = MASKED_NAME if args.data_format == "gemini" else "turn_XX.stream.jsonl"
            raise ValueError(f"--format {args.data_format}: input file must be named {expected}; check --format")
        if args.task or args.task_pattern or args.all:
            raise ValueError("Task selectors require a dataset directory as --input")
        directories = [source.parent]
    elif source.is_dir():
        subdirectories = ("Gemini_tasks_without_reasoning", "Gemini_tasks") if args.data_format == "gemini" else ("tasks",)
        tasks = next((source / name for name in subdirectories if (source / name).is_dir()), source)
        if args.task:
            if any(Path(identifier).name != identifier for identifier in args.task):
                raise ValueError("--task must be a directory name")
            directories = [tasks / identifier for identifier in args.task]
        elif args.task_pattern:
            directories = [path for path in tasks.glob(args.task_pattern) if path.is_dir()]
        elif args.all:
            directories = [path for path in tasks.iterdir() if path.is_dir()
                           and contains_trajectory(path)]
        elif contains_trajectory(tasks):
            directories = [tasks]
        else:
            raise ValueError("For a dataset directory, select --task, --task-pattern, or --all")
    else:
        raise ValueError(f"Input does not exist: {source}")
    directories = sorted(set(path.resolve() for path in directories))
    directories = [path for path in directories
                   if not any(fnmatch(path.name, pattern) for pattern in args.exclude_task_pattern)]
    if args.limit:
        directories = directories[:args.limit]
    if not directories:
        raise ValueError("No matching tasks")
    output = args.output.resolve()
    for directory in directories:
        task_turns(directory, args.data_format)
        if output == directory or output in directory.parents or directory in output.parents:
            raise ValueError("Output must be separate from the original task directories")
    return directories


def source_snapshot(directory: Path, data_format: str = "claude") -> dict[str, str]:
    """Fingerprint every source file used to build generation context."""
    return {name: sha256(path) for name, path in get_format(data_format).snapshot_files(directory).items()}


def generate_slot(source: Path, events: list[dict], slot: dict, connection: Connection,
                  prompt: str, runtime: Path, retries: int, *,
                  turn_context: dict[Path, list[dict]] | None = None) -> dict:
    """Keep one position's context, response and retries in memory."""
    log(f"START {current_thread().name} {source.parent.name}/{source.name}/{slot['slot_id']}")
    adapter = get_format(slot.get("trajectory_format", "claude"))
    payload, images = adapter.request_for_slot(source, events, slot, turn_context=turn_context)
    reference = payload["slots"][0]["original_thinking"]
    estimated_tokens = reference["estimated_tokens"]
    payload["generation_limits"] = {
        "max_output_tokens": connection.max_output_tokens,
        "reference_exceeds_output_limit": estimated_tokens is not None
        and estimated_tokens >= connection.max_output_tokens,
        "token_limit_scope": "entire_response_including_JSON",
    }
    content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]
    for image in images:
        content.extend([{"type": "text", "text": "此前轨迹中的图像 " + image["image_id"]}, image["block"]])
    started = now()
    attempt_usage = []
    for attempt in range(1, retries + 2):
        result = None
        try:
            directory = runtime / source.stem / slot["slot_id"] / f"attempt_{attempt}"
            result = connection.call(content, prompt, directory)
            generated = parse_completion(result.get("result", ""), payload["task_id"],
                                         source.name, {slot["slot_id"]})
            attempt_usage.append({"attempt": attempt, "status": "success",
                                  "model_usage": result.get("modelUsage", {}),
                                  "token_usage": model_token_usage(result.get("modelUsage", {}))})
            return {
                "slot_id": slot["slot_id"], "source_line": slot["row"] + 1,
                "thinking": generated[slot["slot_id"]], "visible_context": payload,
                "image_inputs": images, "requested_model": connection.model,
                "response_models": result.get("response_models", []),
                "agent_version": result.get("agent_version"),
                "model_usage": result.get("modelUsage", {}),
                "attempt_usage": attempt_usage,
                "token_usage": sum_token_usage(item["token_usage"] for item in attempt_usage),
                "cost_usd_equiv": result.get("total_cost_usd"),
                "wall_seconds": result["wall_seconds"], "attempts": attempt,
                "started_at": started, "completed_at": now(),
            }
        except (RuntimeError, ValueError) as error:
            if isinstance(error, CallError):
                usage, complete = error.model_usage, error.usage_complete
            else:
                usage = result.get("modelUsage", {}) if result is not None else {}
                complete = result is not None
            attempt_usage.append({"attempt": attempt, "status": "failed", "error": str(error),
                                  "model_usage": usage, "token_usage": model_token_usage(usage, complete=complete)})
            if attempt > retries or any(word in str(error).lower() for word in ("401", "403", "unauthorized", "git-bash")):
                raise
            log(f"Retry {source.parent.name}/{source.name}/{slot['slot_id']}: {str(error)[:240]}")
            time.sleep(min(2 ** attempt, 8))
    raise AssertionError("Unreachable retry state")


@dataclass
class TaskState:
    """Original turns and in-memory results for one task awaiting publication."""

    directory: Path
    started_at: str
    snapshot: dict[str, str]
    events: dict[Path, list[dict]]
    positions: dict[Path, list[dict]]
    records: dict[Path, dict[str, dict]]
    total: int
    data_format: str = "claude"
    completed: int = 0
    failures: list[str] = field(default_factory=list)


def prepare_task(directory: Path, data_format: str = "claude") -> TaskState:
    """Read all original turns and their blanks in chronological order."""
    started = now()
    adapter = get_format(data_format)
    snapshot = source_snapshot(directory, data_format)
    sources = task_turns(directory, data_format)
    events = {source: adapter.read_events(source) for source in sources}
    positions = {source: adapter.slots(value) for source, value in events.items()}
    total = sum(map(len, positions.values()))
    log(f"Task {directory.name}: {len(sources)} turns, {total} empty thinking blocks")
    return TaskState(directory, started, snapshot, events, positions,
                     {source: {} for source in sources}, total, data_format=data_format)


def save_completed_task(task: TaskState, connection: Connection, prompt: str,
                        output: Path, workers: int, *, depend_on_previous_thinking: bool = False) -> Path:
    """Assemble original-order turns and publish only an entirely successful task."""
    directory = task.directory
    adapter = get_format(task.data_format)
    if task.completed != task.total:
        raise RuntimeError(f"Task {directory.name} is incomplete; no task result saved")
    if task.failures:
        raise RuntimeError(f"Task {directory.name} failed at {len(task.failures)} positions; no task result saved")
    if source_snapshot(directory, task.data_format) != task.snapshot:
        raise RuntimeError(f"Task {directory.name} source files changed; no task result saved")
    turn_bytes: dict[str, bytes] = {}
    turns = []
    image_catalog: dict[str, dict] = {}
    responses: set[str] = set()
    agent_versions: set[str] = set()
    for source, events in task.events.items():
        ordered = [task.records[source][slot["slot_id"]] for slot in task.positions[source]]
        generated = {record["slot_id"]: record["thinking"] for record in ordered}
        patched = adapter.patch(events, generated, connection.model)
        checks = adapter.verify(events, patched)
        if checks["remaining_empty_blocks"]:
            raise RuntimeError(f"Task {directory.name} has unfilled thinking; no task result saved")
        data = "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in patched).encode("utf-8")
        adapter.verify(events, [json.loads(line) for line in data.decode("utf-8").splitlines()])
        turn_bytes[source.name] = data
        descriptions = []
        for record in ordered:
            description = {key: value for key, value in record.items() if key not in ("thinking", "image_inputs")}
            references = []
            for image in record["image_inputs"]:
                key = hashlib.sha256(json.dumps(image["block"], sort_keys=True).encode()).hexdigest()
                image_catalog[key] = image["block"]
                references.append({"image_id": image["image_id"], "image_key": key})
            description["image_inputs"] = references
            descriptions.append(description)
            responses.update(record["response_models"])
            if record["agent_version"]:
                agent_versions.add(record["agent_version"])
        turns.append({"file": source.name, "source_sha256": task.snapshot[source.name],
                      "output_sha256": hashlib.sha256(data).hexdigest(),
                      "verification": checks, "thinking_positions": descriptions,
                      "token_usage": sum_token_usage(record["token_usage"] for record in ordered)})
    metadata = {
        "task_id": directory.name,
        "task": adapter.task_metadata(directory, task.events), "trajectory_format": task.data_format,
        "status": "complete", "generation_type": "kimi_simulated_thinking", "is_original_reasoning": False,
        "model": {"requested": connection.model, "responses": sorted(responses)},
        "agent": {"name": "Claude Code", "versions": sorted(agent_versions), "mode": "bare/print",
                  "executable": str(connection.executable)},
        "started_at": task.started_at, "completed_at": now(), "timezone": "Asia/Shanghai",
        "source_directory": str(directory), "source_hashes": task.snapshot,
        "system_prompt": prompt, "base_url": connection.base_url,
        "max_output_tokens": connection.max_output_tokens,
        "context_policy": "prefix_only_plus_next_fixed_action",
        "depends_on_previous_thinking": depend_on_previous_thinking,
        "concurrency": {"scope": "tasks" if depend_on_previous_thinking else "global", "workers": workers},
        "original_runtime_statistics": "Retained unchanged in JSONL; describe the source run only.",
        "turn_count": len(task.events), "filled_thinking_blocks": task.total, "turns": turns,
        "token_usage_source": "claude_code_reported_modelUsage",
        "token_usage": sum_token_usage(turn["token_usage"] for turn in turns),
        "images": image_catalog,
    }
    if depend_on_previous_thinking:
        metadata["context_policy"] = "prefix_with_generated_thinking_plus_next_fixed_action"
    # Context preparation and serialization must not publish a task after source mutation.
    if source_snapshot(directory, task.data_format) != task.snapshot:
        raise RuntimeError(f"Task {directory.name} source files changed; no task result saved")
    return publish_task(output, directory.name, turn_bytes, metadata)


def process_dependent_task(directory: Path, connection: Connection, prompt: str, output: Path,
                           runtime: Path, workers: int, retries: int, data_format: str = "claude") -> Path:
    """Use one worker for the whole task, adding successful thinking to later requests in memory."""
    task = prepare_task(directory, data_format)
    adapter = get_format(data_format)
    turn_context = copy.deepcopy(task.events)
    for source, positions in task.positions.items():
        for slot in positions:
            progress = f"[{task.completed + 1}/{task.total}] {directory.name}/{source.name}/{slot['slot_id']}"
            try:
                record = generate_slot(source, turn_context[source], slot, connection, prompt, runtime,
                                       retries, turn_context=turn_context)
            except Exception as error:
                raise RuntimeError(f"{progress} failed: {error}; no task result saved") from error
            task.records[source][slot["slot_id"]] = record
            adapter.set_thinking(turn_context[source], slot, record["thinking"])
            task.completed += 1
            log(f"{progress} generated")
    return save_completed_task(task, connection, prompt, output, workers, depend_on_previous_thinking=True)


def process_dependent_tasks(directories: list[Path], connection: Connection, prompt: str, output: Path,
                            workspace: Path, workers: int, retries: int,
                            data_format: str = "claude") -> tuple[dict[Path, Path], dict[Path, str]]:
    """Run at most workers whole tasks concurrently and contain each task's generation or publication failure."""
    saved: dict[Path, Path] = {}
    failures: dict[Path, str] = {}
    runtime_root = workspace / "runtime"
    runtime_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".generation-", dir=runtime_root) as temporary:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="task") as pool:
            pending = {
                pool.submit(process_dependent_task, directory, connection, prompt, output,
                            Path(temporary) / directory.name, workers, retries, data_format): directory
                for directory in directories
            }
            log(f"Task pool: {workers} workers; each worker processes one task's turns and blanks sequentially")
            for future in as_completed(pending):
                directory = pending.pop(future)
                try:
                    target = future.result()
                except Exception as error:
                    failures[directory] = str(error)
                    log(f"FAILED {directory.name}: {error}")
                else:
                    saved[directory] = target
                    log(f"Saved complete task: {target}")
    return saved, failures


def process_tasks(directories: list[Path], connection: Connection, prompt: str, output: Path,
                  workspace: Path, workers: int, retries: int, *,
                  depend_on_previous_thinking: bool = False,
                  data_format: str = "claude") -> tuple[dict[Path, Path], dict[Path, str]]:
    """Select independent blank concurrency or dependent task concurrency; return saved paths and failures."""
    if depend_on_previous_thinking:
        return process_dependent_tasks(directories, connection, prompt, output, workspace, workers, retries, data_format)
    saved: dict[Path, Path] = {}
    failures: dict[Path, str] = {}

    def finish_task(task: TaskState) -> None:
        try:
            target = save_completed_task(task, connection, prompt, output, workers)
        except (ValueError, OSError, RuntimeError) as error:
            failures[task.directory] = str(error)
            log(f"FAILED {task.directory.name}: {error}")
        else:
            saved[task.directory] = target
            log(f"Saved complete task: {target}")

    def work_items() -> Iterator[tuple[TaskState, Path, dict]]:
        for directory in directories:
            try:
                task = prepare_task(directory, data_format)
            except (ValueError, OSError, RuntimeError) as error:
                failures[directory] = str(error)
                log(f"FAILED {directory.name}: {error}")
                continue
            if not task.total:
                finish_task(task)
            for source, positions in task.positions.items():
                for slot in positions:
                    yield task, source, slot

    runtime_root = workspace / "runtime"
    runtime_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".generation-", dir=runtime_root) as temporary:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="thinking") as pool:
            pending: dict[Future[dict], tuple[TaskState, Path, dict]] = {}
            items = work_items()

            def fill_workers() -> None:
                while len(pending) < workers:
                    item = next(items, None)
                    if item is None:
                        return
                    task, source, slot = item
                    future = pool.submit(generate_slot, source, task.events[source], slot, connection,
                                         prompt, Path(temporary) / task.directory.name, retries)
                    pending[future] = item

            log(f"Global pool: {workers} workers shared across all selected tasks and turns")
            fill_workers()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                finished = []
                for future in done:
                    task, source, slot = pending.pop(future)
                    task.completed += 1
                    progress = f"[{task.completed}/{task.total}] {task.directory.name}/{source.name}/{slot['slot_id']}"
                    try:
                        task.records[source][slot["slot_id"]] = future.result()
                    except Exception as error:
                        task.failures.append(f"{source.name}/{slot['slot_id']}: {error}")
                        log(f"{progress} FAILED: {error}")
                    else:
                        log(f"{progress} generated")
                    if task.completed == task.total:
                        finished.append(task)
                fill_workers()
                for task in finished:
                    finish_task(task)
    return saved, failures


def main() -> int:
    # Opus ms-swift rows use a separate storage layout and a native GPT client.
    # Dispatch before parsing the legacy Claude Code options.
    format_parser = argparse.ArgumentParser(add_help=False)
    format_parser.add_argument("--format")
    selected, remaining = format_parser.parse_known_args()
    if selected.format == "opus55":
        from run_opus55 import main as opus55_main
        return opus55_main(remaining)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Dataset, task directory, or any turn file in a task")
    parser.add_argument("--format", dest="data_format", choices=("claude", "gemini", "opus55"), default="claude",
                        help="Input trajectory schema; mismatched data is rejected before API calls")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", action="append", help="Task ID; repeat to select multiple tasks")
    selection.add_argument("--task-pattern", help="Task directory glob, e.g. hard100-*")
    selection.add_argument("--all", action="store_true", help="Process all tasks in the dataset")
    parser.add_argument("--exclude-task-pattern", action="append", default=[],
                        help="Exclude task names matching a glob before --limit; repeat for multiple patterns")
    parser.add_argument("--limit", type=int, help="Maximum number of tasks")
    parser.add_argument("--output", type=Path,
                        help="Default: kimi-claude-thinking or kimi-gemini-thinking, selected by --format")
    parser.add_argument("--workspace", type=Path, default=HERE, help="Project-local temporary Claude Code state")
    parser.add_argument("--env-file", type=Path, help="Read API credentials here at runtime")
    parser.add_argument("--model", help="Override the configured generator model")
    parser.add_argument("--base-url", help="Override the Anthropic-compatible endpoint")
    parser.add_argument("--claude", type=Path, help="Claude Code executable")
    parser.add_argument("--prompt", type=Path, help="Override the format-specific prompt")
    parser.add_argument("--workers", type=int, default=2,
                        help="Concurrent blanks by default; concurrent whole tasks with --depend-on-previous-thinking")
    parser.add_argument("--depend-on-previous-thinking", action="store_true",
                        help="Include earlier generated thinking; each worker processes one whole task sequentially")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per Claude Code call")
    parser.add_argument("--max-output-tokens", type=int, default=12000)
    parser.add_argument("--dry-run", action="store_true", help="Show complete-task counts without API calls or writes")
    args = parser.parse_args()
    args.output = args.output or HERE.parent / f"kimi-{args.data_format}-thinking"
    args.prompt = args.prompt or HERE / ("simulation_prompt_gemini.txt" if args.data_format == "gemini" else "simulation_prompt.txt")
    if args.workers < 1 or args.retries < 0 or args.timeout < 1 or args.max_output_tokens < 1024:
        parser.error("Require workers >= 1, retries >= 0, timeout >= 1, max-output-tokens >= 1024")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    tasks = select_tasks(args)
    adapter = get_format(args.data_format)
    sources = [source for directory in tasks for source in task_turns(directory, args.data_format)]
    total = sum(len(adapter.slots(adapter.read_events(source))) for source in sources)
    log(json.dumps({"tasks": len(tasks), "turns": len(sources), "empty_blocks": total,
                    "workers": args.workers, "format": args.data_format,
                    "worker_scope": "tasks" if args.depend_on_previous_thinking else "global",
                    "depends_on_previous_thinking": args.depend_on_previous_thinking,
                    "output": str(args.output.resolve())}, ensure_ascii=False))
    if args.dry_run:
        return 0
    settings_path = HERE / "connection.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    env_file = args.env_file or Path(settings.get("credential_source", ".env"))
    env = read_env(env_file)
    executable = args.claude or Path(settings.get("claude_executable") or shutil.which("claude") or "claude")
    if not executable.is_file():
        raise ValueError("Claude Code executable not found; run bootstrap.py install or specify --claude")
    model = args.model or env.get("COSERVE_MODEL") or env.get("ANTHROPIC_MODEL") or settings.get("model")
    base_url = args.base_url or env.get("ANTHROPIC_BASE_URL") or env.get("COSERVE_BASE_URL") or settings.get("base_url")
    if not model or not base_url or not base_url.startswith(("https://", "http://")):
        raise ValueError("Configure a generator model and an HTTP(S) endpoint")
    connection = Connection(executable.resolve(), env_file.resolve(), base_url, model,
                            args.max_output_tokens, args.timeout)
    prompt = args.prompt.read_text(encoding="utf-8")
    saved, failures = process_tasks(tasks, connection, prompt, args.output.resolve(),
                                    args.workspace.resolve(), args.workers, args.retries,
                                    depend_on_previous_thinking=args.depend_on_previous_thinking,
                                    data_format=args.data_format)
    log(f"Completed {len(saved)}/{len(tasks)} tasks; failed {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
