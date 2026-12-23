"""Check Gemini masking, causal step slicing, explicit format errors and complete-task publication."""
import base64
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from connection import Connection
import gemini_trajectory as gemini
from mask_gemini import TextCounter, mask_task
import run
import trajectory as claude

TEST_ROOT = Path(__file__).parent
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jP9sAAAAASUVORK5CYII=")
USAGE = {"kimi-test": {"inputTokens": 100, "outputTokens": 30}}


def fixture(root):
    directory = root / "Gemini_tasks" / "task-gemini"
    (directory / "images").mkdir(parents=True)
    for name in ("past.png", "future.png"):
        (directory / "images" / name).write_bytes(PNG)
    steps = []
    for number in (1, 2, 3):
        calls = [{"id": f"call-{number}-{index}", "type": "function", "function": {
            "name": "Bash", "arguments": json.dumps({"command": f"command-{number}-{index}"})}}
            for index in range(2 if number == 2 else 1)] if number < 3 else []
        results = [{"tool_use_id": call["id"], "is_error": number == 2,
                    "content": "PAST_RESULT" if number == 1 else "FUTURE_RESULT",
                    "images": [f"/export/images/{'past' if number == 1 else 'future'}.png"]}
                   for call in calls]
        steps.append({"step": number, "is_final": number == 3,
            "reasoning_content": f"UNIQUE_ORIGINAL_REASON_{number}\n推理正文" if number < 3 else "",
            "content": "" if number < 3 else "API Error: source final error",
            "tool_calls": calls, "tool_results": results,
            "step_images": [f"/export/images/{'past' if number == 1 else 'future'}.png"] if number < 3 else [],
            "has_error": number == 2, "usage": {"output_tokens_details": {"thinking_tokens": 0}}})
    raw = {"task_id": directory.name, "system_prompt": "Original system instructions",
           "castudio_context": "Original CAD environment", "user_prompt": "USER_TASK",
           "workspace": "/original/workspace", "tools": [],
           "images": ["/export/images/past.png", "/export/images/future.png"],
           "needs_multi_turn": False, "steps": steps}
    source = directory / "raw_trajectory.json"
    source.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return source, raw


class GeminiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.original, self.raw = fixture(self.root)
        self.masked_root = self.root / "Gemini_tasks_without_reasoning"
        self.counter = TextCounter("characters")
        mask_task(self.original, self.masked_root, self.counter)
        self.directory = self.masked_root / self.original.parent.name
        self.source = self.directory / gemini.MASKED_NAME
        self.events = gemini.read_events(self.source)

    def test_masked_jsonl_contains_only_empty_reasons_and_exact_counts_and_preserves_steps(self):
        self.assertEqual({path.name for path in self.directory.iterdir()}, {gemini.MASKED_NAME})
        lines = self.source.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(self.events[0]["step_count"], 3)
        for event, original in zip(self.events[1:], self.raw["steps"]):
            self.assertEqual(event["reasoning_content"], "")
            self.assertEqual(event["reasoning_metadata"]["original_characters"], len(original["reasoning_content"]))
            self.assertIsNone(event["reasoning_metadata"]["tokens"])
            restored = {key: value for key, value in event.items() if key not in ("type", "reasoning_metadata")}
            restored["reasoning_content"] = original["reasoning_content"]
            self.assertEqual(restored, original)
        self.assertNotIn("UNIQUE_ORIGINAL_REASON", self.source.read_text(encoding="utf-8"))
        self.assertEqual(json.loads(self.original.read_text(encoding="utf-8")), self.raw)
        self.assertEqual(len(gemini.slots(self.events)), 2)

    def test_context_omits_current_results_error_flags_and_future_images(self):
        first, second = gemini.slots(self.events)
        initial, images = gemini.request_for_slot(self.source, self.events, first)
        self.assertEqual(images, [])
        self.assertNotIn("PAST_RESULT", json.dumps(initial))
        self.assertNotIn("future.png", json.dumps(initial))
        later, images = gemini.request_for_slot(self.source, self.events, second)
        text = json.dumps(later)
        self.assertIn("PAST_RESULT", text)
        self.assertNotIn("FUTURE_RESULT", text)
        self.assertNotIn("future.png", text)
        self.assertNotIn("UNIQUE_ORIGINAL_REASON", text)
        self.assertNotIn("has_error", later["slots"][0]["next_fixed_assistant_action"])
        self.assertEqual(len(later["slots"][0]["next_fixed_assistant_action"]["tool_calls"]), 2)
        self.assertEqual(len(images), 1)
        self.assertEqual(base64.b64decode(images[0]["block"]["source"]["data"]), PNG)

    def test_images_must_exist_in_the_original_local_asset_directory(self):
        (self.original.parent / "images" / "past.png").unlink()
        with self.assertRaisesRegex(ValueError, "image is missing"):
            gemini.request_for_slot(self.source, self.events, gemini.slots(self.events)[1])

    def test_verifier_rejects_action_changes_and_missing_fills(self):
        generated = {slot["slot_id"]: "中文决策说明" for slot in gemini.slots(self.events)}
        completed = gemini.patch(self.events, generated, "kimi-test")
        self.assertEqual(gemini.verify(self.events, completed)["remaining_empty_blocks"], 0)
        changed = copy.deepcopy(completed)
        changed[1]["tool_calls"][0]["function"]["arguments"] = "modified"
        with self.assertRaisesRegex(ValueError, "non-target"):
            gemini.verify(self.events, changed)
        completed[1]["reasoning_content"] = ""
        with self.assertRaisesRegex(ValueError, "Unfilled"):
            gemini.verify(self.events, completed)

    def test_wrong_formats_and_unmasked_sources_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "--format claude"):
            claude.read_events(self.source)
        wrong = self.root / gemini.MASKED_NAME
        wrong.write_text(json.dumps({"type": "assistant", "message": {"content": []}}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "--format gemini"):
            gemini.read_events(wrong)
        with self.assertRaisesRegex(ValueError, "mask_gemini"):
            gemini.task_files(self.original.parent)
        leaked = copy.deepcopy(self.events)
        leaked[1]["reasoning_content"] = "original reasoning left behind"
        wrong.write_text("".join(json.dumps(event) + "\n" for event in leaked), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "still contains original"):
            gemini.read_events(wrong)

    def test_cli_format_mismatch_fails_before_model_connection(self):
        cases = [
            ["--format", "claude", "--input", str(self.source)],
            ["--format", "gemini", "--input", str(self.original.parent)],
        ]
        for arguments in cases:
            with self.subTest(arguments=arguments), patch("sys.argv", ["run.py", *arguments, "--dry-run"]), \
                    patch.object(Connection, "call") as call:
                with self.assertRaisesRegex(ValueError, "--format"):
                    run.main()
                call.assert_not_called()

    def test_both_worker_modes_reconstruct_gemini_without_reading_original_reason_file(self):
        connection = Connection(Path("claude.exe"), Path(".env"), "https://example.test", "kimi-test")
        original_read_bytes = Path.read_bytes
        original_read_text = Path.read_text

        def forbid_raw_bytes(path):
            if path == self.original:
                raise AssertionError("Completion must not read the unmasked Gemini source")
            return original_read_bytes(path)

        def forbid_raw_text(path, *args, **kwargs):
            if path == self.original:
                raise AssertionError("Completion must not read the unmasked Gemini source")
            return original_read_text(path, *args, **kwargs)

        def complete(content, prompt, directory):
            payload = json.loads(content[0]["text"])
            position = payload["slots"][0]
            result = {"task_id": payload["task_id"], "turn_file": payload["turn_file"],
                      "generation_type": "kimi_simulated_thinking", "slots": [{
                          "slot_id": position["slot_id"], "thinking": f"GENERATED_STEP_{position['step_id']} 中文决策"}]}
            return {"result": json.dumps(result), "modelUsage": USAGE, "wall_seconds": 0.1}

        for depends in (False, True):
            with self.subTest(depends=depends), patch.object(Connection, "call", side_effect=complete), \
                    patch("run.log"), patch.object(Path, "read_bytes", new=forbid_raw_bytes), \
                    patch.object(Path, "read_text", new=forbid_raw_text):
                saved, failures = run.process_tasks([self.directory], connection, "prompt", self.root / "results",
                    self.root / "work", 2, 0, data_format="gemini", depend_on_previous_thinking=depends)
            self.assertEqual(failures, {})
            target = saved[self.directory]
            self.assertEqual({path.name for path in target.iterdir()}, {gemini.MASKED_NAME, "metadata.json"})
            completed = gemini.read_events(target / gemini.MASKED_NAME)
            self.assertEqual(gemini.verify(self.events, completed)["filled_empty_blocks"], 2)
            self.assertEqual(completed[-1]["reasoning_content"], "")
            metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["trajectory_format"], "gemini")
            self.assertEqual(metadata["token_usage"]["total_tokens"], 260)
            second = metadata["turns"][0]["thinking_positions"][1]["visible_context"]
            self.assertEqual("GENERATED_STEP_1" in json.dumps(second), depends)
            self.assertNotIn("FUTURE_RESULT", json.dumps(second))

    def test_failed_gemini_reason_never_publishes_partial_task(self):
        connection = Connection(Path("claude.exe"), Path(".env"), "https://example.test", "kimi-test")
        output = self.root / "results"
        with patch.object(Connection, "call", side_effect=RuntimeError("generation failed")), patch("run.log"):
            saved, failures = run.process_tasks([self.directory], connection, "prompt", output,
                self.root / "work", 2, 0, data_format="gemini", depend_on_previous_thinking=True)
        self.assertEqual(saved, {})
        self.assertEqual(set(failures), {self.directory})
        self.assertFalse(output.exists())

    def test_masking_rejects_duplicate_steps_and_existing_outputs(self):
        with self.assertRaisesRegex(ValueError, "already exists"):
            mask_task(self.original, self.masked_root, self.counter)
        invalid = copy.deepcopy(self.raw)
        invalid["steps"][1]["step"] = invalid["steps"][0]["step"]
        self.original.write_text(json.dumps(invalid), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate step"):
            mask_task(self.original, self.root / "invalid-output", self.counter)


if __name__ == "__main__":
    unittest.main()
