"""Check whole-task publication, numbered runs, failures and memory-only generation."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from connection import Connection
import run
from storage import publish_task
from trajectory import read_events, request_for_slot, slots, verify
from token_usage import model_token_usage

TEST_ROOT = Path(__file__).parent


def fixture(root, name="task", turns=2):
    directory = root / "source" / name
    directory.mkdir(parents=True)
    (directory / "task.json").write_text(json.dumps({"task_id": name, "prompt": "USER1"}), encoding="utf-8")
    (directory / "result.json").write_text(json.dumps({"agent_turns": turns}), encoding="utf-8")
    (directory / "conversation.json").write_text(json.dumps([
        {"role": "user", "content": "USER1"}, {"role": "assistant", "content": "ANSWER1"},
        {"role": "user", "content": "USER2"}, {"role": "assistant", "content": "ANSWER2"},
    ]), encoding="utf-8")
    for number in range(1, turns + 1):
        events = [
            {"type": "system", "subtype": "init", "session_id": "one-session"},
            {"type": "assistant", "message": {"content": [
                {"type": "thinking", "thinking": "", "signature": "old-signature"}]}},
            {"type": "assistant", "message": {"content": [
                {"type": "text", "text": f"ANSWER{number}"}]}},
        ]
        (directory / f"turn_{number:02d}.stream.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    return directory


def fake_generation(source, events, slot, connection, prompt, runtime, retries, *, turn_context=None):
    context, images = request_for_slot(source, events, slot, turn_context=turn_context)
    usage = {"kimi-test": {"inputTokens": 100, "outputTokens": 30, "cacheReadInputTokens": 20,
                            "cacheCreationInputTokens": 5, "thinkingTokens": 10}}
    return {"slot_id": slot["slot_id"], "source_line": slot["row"] + 1,
            "thinking": "模拟决策说明" * 15, "visible_context": context, "image_inputs": images,
            "requested_model": connection.model, "response_models": ["kimi-response"],
            "agent_version": "2.1.test", "wall_seconds": 0.1, "model_usage": usage,
            "token_usage": model_token_usage(usage), "attempt_usage": []}


class TaskOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = fixture(self.root)
        self.output = self.root / "output"
        self.workspace = self.root / "workspace"
        self.connection = Connection(Path("claude.exe"), Path(".env"), "https://example.test", "kimi-test")
        self.silence = patch("run.log")
        self.silence.start()
        self.addCleanup(self.silence.stop)

    def process(self, *, depend_on_previous_thinking=False):
        saved, failures = run.process_tasks([self.source], self.connection, "test prompt",
                                           self.output, self.workspace, 2, 0,
                                           depend_on_previous_thinking=depend_on_previous_thinking)
        if failures:
            raise RuntimeError(failures[self.source])
        return saved[self.source]

    def test_global_workers_reuse_capacity_across_turns_and_publish_other_tasks_while_one_waits(self):
        second = fixture(self.root, "task2", 3)
        first_turns_started = Event()
        second_saved = Event()
        release_first = Event()
        lock = Lock()
        active = 0
        peak = 0
        started_turns = set()
        runtimes = {}

        def controlled_generation(source, events, slot, connection, prompt, runtime, retries):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                runtimes[source.parent] = runtime
                if source.parent == self.source:
                    started_turns.add(source.name)
                    if len(started_turns) == 2:
                        first_turns_started.set()
            try:
                gate = release_first if source.parent == self.source else first_turns_started
                if not gate.wait(10):
                    raise RuntimeError("Concurrent generation did not reach the test gate")
                result = fake_generation(source, events, slot, connection, prompt, runtime, retries)
                result["thinking"] = f"{source.parent.name}/{source.name}/{slot['slot_id']} " + result["thinking"]
                return result
            finally:
                with lock:
                    active -= 1

        def record_publication(output, name, turns, metadata):
            target = publish_task(output, name, turns, metadata)
            if name == second.name:
                second_saved.set()
            return target

        with patch("run.generate_slot", side_effect=controlled_generation), \
                patch("run.publish_task", side_effect=record_publication), \
                ThreadPoolExecutor(max_workers=1) as coordinator:
            future = coordinator.submit(run.process_tasks, [self.source, second], self.connection,
                                        "prompt", self.output, self.workspace, 3, 0)
            try:
                self.assertTrue(first_turns_started.wait(10), "Both turns must start before either finishes")
                self.assertTrue(second_saved.wait(10), "A free worker must complete another task")
                self.assertFalse((self.output / self.source.name).exists())
                self.assertEqual({path.name for path in (self.output / second.name / "1").iterdir()},
                                 {"metadata.json", "turn_01.stream.jsonl", "turn_02.stream.jsonl",
                                  "turn_03.stream.jsonl"})
            finally:
                release_first.set()
            saved, failures = future.result(timeout=10)
        self.assertEqual(failures, {})
        self.assertEqual(peak, 3)
        self.assertNotEqual(runtimes[self.source], runtimes[second])
        self.assertEqual(list((self.workspace / "runtime").iterdir()), [])
        for directory, target in saved.items():
            metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["concurrency"], {"scope": "global", "workers": 3})
            self.assertEqual(metadata["token_usage"]["total_tokens"], 155 * metadata["turn_count"])
            for source in run.task_turns(directory):
                original = read_events(source)
                completed = read_events(target / source.name)
                for slot in slots(original):
                    text = completed[slot["row"]]["message"]["content"][slot["block"]]["thinking"]
                    self.assertTrue(text.startswith(f"{directory.name}/{source.name}/{slot['slot_id']} "))
                self.assertEqual(verify(original, completed)["remaining_empty_blocks"], 0)

    def test_failed_task_does_not_prevent_other_tasks_from_being_saved(self):
        second = fixture(self.root, "task2", 2)

        def fail_one(source, *args):
            if source.parent == self.source and source.name == "turn_02.stream.jsonl":
                raise RuntimeError("one blank failed")
            return fake_generation(source, *args)

        with patch("run.generate_slot", side_effect=fail_one):
            saved, failures = run.process_tasks([self.source, second], self.connection, "prompt",
                                               self.output, self.workspace, 3, 0)
        self.assertEqual(set(saved), {second})
        self.assertEqual(set(failures), {self.source})
        self.assertIn("no task result saved", failures[self.source])
        self.assertFalse((self.output / self.source.name).exists())
        self.assertEqual(list((self.workspace / "runtime").iterdir()), [])

    def test_unreadable_task_does_not_prevent_other_tasks_from_being_scheduled(self):
        second = fixture(self.root, "task2", 1)
        (self.source / "turn_01.stream.jsonl").write_text("invalid json\n", encoding="utf-8")
        with patch("run.generate_slot", side_effect=fake_generation):
            saved, failures = run.process_tasks([self.source, second], self.connection, "prompt",
                                               self.output, self.workspace, 3, 0)
        self.assertEqual(set(saved), {second})
        self.assertEqual(set(failures), {self.source})
        self.assertFalse((self.output / self.source.name).exists())

    def test_task_without_empty_blocks_is_saved_without_generation(self):
        for source in run.task_turns(self.source):
            events = read_events(source)
            events[1]["message"]["content"][0]["thinking"] = "existing thought"
            source.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        for depends in (False, True):
            with self.subTest(depends_on_previous_thinking=depends):
                with patch("run.generate_slot") as generate:
                    target = self.process(depend_on_previous_thinking=depends)
                generate.assert_not_called()
                metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(metadata["filled_thinking_blocks"], 0)
                self.assertEqual(metadata["turn_count"], 2)
                self.assertEqual(metadata["depends_on_previous_thinking"], depends)

    def test_single_file_selects_complete_task_and_missing_round_is_rejected(self):
        args = SimpleNamespace(input=self.source / "turn_02.stream.jsonl", task=None, task_pattern=None,
                               all=False, exclude_task_pattern=[], limit=None, output=self.output, data_format="claude")
        self.assertEqual(run.select_tasks(args), [self.source.resolve()])
        self.assertEqual(len(run.task_turns(self.source)), 2)
        (self.source / "turn_01.stream.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "missing or repeats"):
            run.select_tasks(args)

    def test_limit_selects_whole_tasks(self):
        fixture(self.root, "task2", 3)
        args = SimpleNamespace(input=self.root / "source", task=None, task_pattern=None,
                               all=True, exclude_task_pattern=[], limit=1, output=self.output, data_format="claude")
        selected = run.select_tasks(args)
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(run.task_turns(selected[0])), 2)

    def test_later_turn_failure_saves_no_results_or_completion_cache(self):
        def fail_later(source, *args):
            if source.name == "turn_02.stream.jsonl":
                raise RuntimeError("second round failed")
            return fake_generation(source, *args)
        with patch("run.generate_slot", side_effect=fail_later):
            with self.assertRaisesRegex(RuntimeError, "no task result saved"):
                self.process()
        self.assertFalse(self.output.exists())
        self.assertEqual(list((self.workspace / "runtime").iterdir()), [])

    def test_success_saves_only_metadata_and_all_original_turn_names(self):
        with patch("run.generate_slot", side_effect=fake_generation):
            target = self.process()
        self.assertEqual(target.relative_to(self.output), Path("task/1"))
        self.assertEqual({path.name for path in target.iterdir()},
                         {"metadata.json", "turn_01.stream.jsonl", "turn_02.stream.jsonl"})
        metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["completion_index"], 1)
        self.assertEqual(metadata["turn_count"], 2)
        self.assertEqual(metadata["agent"]["name"], "Claude Code")
        self.assertEqual(metadata["model"]["requested"], "kimi-test")
        self.assertEqual(metadata["token_usage"]["input_tokens"], 250)
        self.assertEqual(metadata["token_usage"]["output_tokens"], 60)
        self.assertEqual(metadata["token_usage"]["total_tokens"], 310)
        self.assertEqual(metadata["token_usage"]["thinking_tokens"], 20)
        self.assertTrue(metadata["token_usage"]["complete"])
        self.assertEqual([turn["token_usage"]["total_tokens"] for turn in metadata["turns"]], [155, 155])
        self.assertIn("USER1", json.dumps(metadata["turns"][0]["thinking_positions"][0]["visible_context"]))
        for source in self.source.glob("turn_*.stream.jsonl"):
            self.assertEqual(verify(read_events(source), read_events(target / source.name))["remaining_empty_blocks"], 0)

    def test_repeated_completion_generates_again_and_preserves_previous_version(self):
        with patch("run.generate_slot", side_effect=fake_generation) as generate:
            first = self.process()
            original = (first / "metadata.json").read_bytes()
            second = self.process()
        self.assertEqual((first.relative_to(self.output), second.relative_to(self.output)),
                         (Path("task/1"), Path("task/2")))
        self.assertEqual(generate.call_count, 4)
        self.assertEqual((first / "metadata.json").read_bytes(), original)

    def test_metadata_preserves_visible_images_without_duplicate_image_bytes(self):
        source = self.source / "turn_01.stream.jsonl"
        events = read_events(source)
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abcd"}}
        events.insert(1, {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "image-read", "content": [image]}]}})
        source.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        with patch("run.generate_slot", side_effect=fake_generation):
            target = self.process()
        metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(len(metadata["images"]), 1)
        for turn in metadata["turns"]:
            position = turn["thinking_positions"][0]
            self.assertEqual(len(position["image_inputs"]), 1)
            key = position["image_inputs"][0]["image_key"]
            self.assertEqual(metadata["images"][key], image)

    def test_source_change_prevents_publication(self):
        def mutate_source(*args):
            result = fake_generation(*args)
            (self.source / "agent_instructions.md").write_text("changed", encoding="utf-8")
            return result
        with patch("run.generate_slot", side_effect=mutate_source):
            with self.assertRaisesRegex(RuntimeError, "source files changed"):
                self.process()
        self.assertFalse(self.output.exists())

    def test_disk_write_failure_leaves_no_partial_directory_or_consumed_index(self):
        contents = {"turn_01.stream.jsonl": b'{}\n', "turn_02.stream.jsonl": b'{}\n'}
        original_write = Path.write_bytes
        def fail_second(path, data):
            if path.name == "turn_02.stream.jsonl":
                raise OSError("disk write failed")
            return original_write(path, data)
        with patch.object(Path, "write_bytes", new=fail_second):
            with self.assertRaisesRegex(OSError, "disk write failed"):
                publish_task(self.output, "task", contents, {})
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertEqual(publish_task(self.output, "task", contents, {}).relative_to(self.output), Path("task/1"))

    def test_concurrent_publications_have_distinct_numbered_directories(self):
        self.output.mkdir()
        contents = {"turn_01.stream.jsonl": b'{}\n'}
        with ThreadPoolExecutor(max_workers=2) as pool:
            targets = list(pool.map(lambda _: publish_task(self.output, "task", contents, {}), range(2)))
        self.assertEqual({path.relative_to(self.output) for path in targets}, {Path("task/1"), Path("task/2")})
        for target in targets:
            metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(target.parent.name, "task")
            self.assertEqual(target.name, str(metadata["completion_index"]))

    def test_cli_response_is_kept_in_memory(self):
        env_file = self.root / ".env"
        env_file.write_text("KIMI_API_KEY=test-only-key\n", encoding="utf-8")
        connection = Connection(Path("claude.exe"), env_file, "https://example.test", "kimi-test")
        runtime = self.root / "runtime"
        response = [
            {"type": "system", "subtype": "init", "claude_code_version": "2.1.test"},
            {"type": "assistant", "message": {"model": "kimi-response"}},
            {"type": "result", "is_error": False, "result": "completed"},
        ]
        completed = subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, response)), "")
        with patch("connection.subprocess.run", return_value=completed):
            result = connection.call([{"type": "text", "text": "request"}], "prompt", runtime)
        self.assertEqual(result["result"], "completed")
        self.assertEqual(result["response_models"], ["kimi-response"])
        self.assertEqual([path for path in runtime.rglob("*") if path.is_file()], [])


if __name__ == "__main__":
    unittest.main()
