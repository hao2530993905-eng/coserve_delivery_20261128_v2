"""Publish each complete generation under task_name/index/."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import tempfile

from gemini_trajectory import MASKED_NAME


def publish_task(output: Path, task_name: str, turns: dict[str, bytes], metadata: dict) -> Path:
    """Write verified complete turns, then atomically expose the task directory."""
    if not turns:
        raise ValueError("Cannot publish a task without completed turns")
    if Path(task_name).name != task_name or task_name in (".", ".."):
        raise ValueError("Task name must be one directory name")
    for name, content in turns.items():
        if Path(name).name != name or not (re.fullmatch(r"turn_\d+\.stream\.jsonl", name) or name == MASKED_NAME):
            raise ValueError(f"Unexpected turn filename: {name}")
        if not content:
            raise ValueError(f"Completed turn is empty: {name}")
    output.mkdir(parents=True, exist_ok=True)
    task_directory = output / task_name
    # This function is reached only after every turn has passed verification.
    with tempfile.TemporaryDirectory(prefix=f".{task_name}-", dir=output) as temporary:
        staging = Path(temporary)
        for name, content in turns.items():
            path = staging / name
            path.write_bytes(content)
            if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(content).digest():
                raise OSError(f"Completed turn did not persist correctly: {name}")
        while True:
            used = [int(entry.name) for entry in task_directory.iterdir()
                    if re.fullmatch(r"[1-9]\d*", entry.name)] if task_directory.exists() else []
            index = max(used, default=0) + 1
            target = task_directory / str(index)
            description = {**metadata, "completion_index": index}
            (staging / "metadata.json").write_text(
                json.dumps(description, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            task_directory.mkdir(exist_ok=True)
            if target.exists():
                continue
            try:
                staging.rename(target)
            except OSError:
                if target.exists():
                    continue
                raise
            return target
