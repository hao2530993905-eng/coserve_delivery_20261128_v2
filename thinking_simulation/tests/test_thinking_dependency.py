"""Check generated-history propagation and whole-task worker ownership without API calls."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
from threading import Event, Lock, current_thread
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from connection import Connection
import run
from storage import publish_task
from test_task_output import fake_generation, fixture
from trajectory import read_events, slots, verify

TEST_ROOT = Path(__file__).parent
USAGE = {"kimi-test": {"inputTokens": 100, "outputTokens": 30, "cacheReadInputTokens": 20,
                       "cacheCreationInputTokens": 5, "thinkingTokens": 10}}


class ThinkingDependencyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = fixture(self.root)
        self.output = self.root / "output"
        self.workspace = self.root / "workspace"
        self.connection = Connection(Path("claude.exe"), Path(".env"), "https://example.test", "kimi-test")
        silence = patch("run.log")
        silence.start()
        self.addCleanup(silence.stop)

    def test_flag_controls_generated_history_within_message_turn_and_across_turns(self):
        first = self.source / "turn_01.stream.jsonl"
        events = read_events(first)
        blank = {"type": "thinking", "thinking": "", "signature": "old"}
        events[1]["message"]["content"] = [dict(blank), dict(blank),
                                             {"type": "text", "text": "FIRST_FIXED_ACTION"}]
        events.insert(2, {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "first", "content": "FIRST_ACTION_OBSERVATION"}]}})
        events.insert(3, {"type": "assistant", "message": {"content": [dict(blank)]}})
        events.append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "last", "content": "FUTURE_END_TURN1"}]}})
        first.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        sources = run.task_turns(self.source)
        original = {source: source.read_bytes() for source in sources}
        positions = [(source.name, slot["slot_id"]) for source in sources for slot in slots(read_events(source))]
        labels = {position: f"SYNTHETIC_{position[0]}_{position[1]}_" + "模拟决策说明" * 15
                  for position in positions}

        def completion(content, prompt, directory):
            payload = json.loads(content[0]["text"])
            position = (payload["turn_file"], payload["slots"][0]["slot_id"])
            result = {"task_id": self.source.name, "turn_file": position[0],
                      "generation_type": "kimi_simulated_thinking",
                      "slots": [{"slot_id": position[1], "thinking": labels[position]}]}
            return {"result": json.dumps(result), "modelUsage": USAGE, "wall_seconds": 0.1}

        for depends in (False, True):
            with self.subTest(depends_on_previous_thinking=depends):
                with patch.object(Connection, "call", side_effect=completion):
                    saved, failures = run.process_tasks([self.source], self.connection, "prompt",
                                                       self.output, self.workspace, 4, 0,
                                                       depend_on_previous_thinking=depends)
                self.assertEqual(failures, {})
                target = saved[self.source]
                metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(metadata["depends_on_previous_thinking"], depends)
                self.assertEqual(metadata["concurrency"], {"scope": "tasks" if depends else "global", "workers": 4})
                expected_policy = "prefix_with_generated_thinking_plus_next_fixed_action" if depends \
                    else "prefix_only_plus_next_fixed_action"
                self.assertEqual(metadata["context_policy"], expected_policy)
                self.assertEqual(metadata["token_usage"]["total_tokens"], 155 * len(positions))
                contexts = [position["visible_context"] for turn in metadata["turns"]
                            for position in turn["thinking_positions"]]
                for index, context in enumerate(contexts):
                    self.assertEqual(context["depends_on_previous_thinking"], depends)
                    text = json.dumps(context, ensure_ascii=False)
                    for earlier in positions[:index]:
                        if depends:
                            self.assertIn(labels[earlier], text)
                        else:
                            self.assertNotIn(labels[earlier], text)
                    for future in positions[index:]:
                        self.assertNotIn(labels[future], text)
                    if index < 3:
                        self.assertNotIn("FUTURE_END_TURN1", text)
                    if index < 2:
                        self.assertNotIn("FIRST_ACTION_OBSERVATION", text)
                if depends:
                    self.assertIn(labels[positions[0]], json.dumps(contexts[1]["same_message_earlier_blocks"],
                                                                  ensure_ascii=False))
                    for earlier in positions[:3]:
                        self.assertIn(labels[earlier], json.dumps(contexts[3]["earlier_turn_observations"],
                                                                  ensure_ascii=False))
                for source in sources:
                    self.assertEqual(source.read_bytes(), original[source])
                    self.assertEqual(verify(read_events(source), read_events(target / source.name))[
                        "remaining_empty_blocks"], 0)

    def test_task_workers_keep_ownership_and_reuse_capacity_for_queued_tasks(self):
        second = fixture(self.root, "task2", 2)
        third = fixture(self.root, "task3", 1)
        first_started = Event()
        third_saved = Event()
        release_first = Event()
        lock = Lock()
        active = 0
        peak = 0
        threads = {}
        calls = {}

        def controlled(source, *args, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                calls.setdefault(source.parent, []).append(source.name)
                threads.setdefault(source.parent, set()).add(current_thread().name)
            try:
                if source.parent == self.source:
                    first_started.set()
                    gate = release_first
                else:
                    gate = first_started
                if not gate.wait(10):
                    raise RuntimeError("Concurrent task generation did not reach the test gate")
                return fake_generation(source, *args, **kwargs)
            finally:
                with lock:
                    active -= 1

        def publication(output, name, turns, metadata):
            target = publish_task(output, name, turns, metadata)
            if name == third.name:
                third_saved.set()
            return target

        with patch("run.generate_slot", side_effect=controlled), \
                patch("run.publish_task", side_effect=publication), \
                ThreadPoolExecutor(max_workers=1) as coordinator:
            future = coordinator.submit(run.process_tasks, [self.source, second, third], self.connection,
                                        "prompt", self.output, self.workspace, 2, 0,
                                        depend_on_previous_thinking=True)
            try:
                self.assertTrue(first_started.wait(10))
                self.assertTrue(third_saved.wait(10), "The worker completing task2 must take task3")
                self.assertFalse((self.output / self.source.name).exists())
                self.assertTrue((self.output / second.name / "1" / "metadata.json").exists())
            finally:
                release_first.set()
            saved, failures = future.result(timeout=10)
        self.assertEqual(failures, {})
        self.assertEqual(set(saved), {self.source, second, third})
        self.assertEqual(peak, 2)
        self.assertTrue(all(len(names) == 1 for names in threads.values()))
        self.assertEqual(threads[second], threads[third])
        self.assertNotEqual(threads[self.source], threads[second])
        self.assertEqual(calls[self.source], ["turn_01.stream.jsonl", "turn_02.stream.jsonl"])
        self.assertEqual(calls[second], ["turn_01.stream.jsonl", "turn_02.stream.jsonl"])
        self.assertEqual(list((self.workspace / "runtime").iterdir()), [])

    def test_failed_blank_stops_remaining_task_steps_and_other_tasks_continue(self):
        second = fixture(self.root, "task2", 2)
        first = self.source / "turn_01.stream.jsonl"
        events = read_events(first)
        events.insert(2, {"type": "assistant", "message": {"content": [
            {"type": "thinking", "thinking": "", "signature": "old"}]}})
        first.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        seen = []

        def fail_second_blank(source, events, slot, *args, **kwargs):
            if source.parent == self.source:
                seen.append((source.name, slot["slot_id"]))
                if len(seen) == 2:
                    raise RuntimeError("second blank failed")
            return fake_generation(source, events, slot, *args, **kwargs)

        with patch("run.generate_slot", side_effect=fail_second_blank):
            saved, failures = run.process_tasks([self.source, second], self.connection, "prompt",
                                               self.output, self.workspace, 2, 0,
                                               depend_on_previous_thinking=True)
        self.assertEqual(seen, [(first.name, "line_2_block_0"), (first.name, "line_3_block_0")])
        self.assertEqual(set(saved), {second})
        self.assertEqual(set(failures), {self.source})
        self.assertIn("no task result saved", failures[self.source])
        self.assertFalse((self.output / self.source.name).exists())
        self.assertEqual(list((self.workspace / "runtime").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
