"""Check generator accounting across cache usage, retries and interrupted calls."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from connection import CallError, Connection, reported_usage
from token_usage import model_token_usage, sum_token_usage
from trajectory import read_events, slots
import run

TEST_ROOT = Path(__file__).parent
USAGE = {"kimi-test": {"inputTokens": 100, "outputTokens": 30, "cacheReadInputTokens": 20,
                        "cacheCreationInputTokens": 5, "thinkingTokens": 10}}


class TokenUsageTests(unittest.TestCase):
    def test_cache_is_input_and_thinking_is_not_counted_again(self):
        result = model_token_usage(USAGE)
        self.assertEqual(result["uncached_input_tokens"], 100)
        self.assertEqual(result["input_tokens"], 125)
        self.assertEqual(result["output_tokens"], 30)
        self.assertEqual(result["thinking_tokens"], 10)
        self.assertEqual(result["total_tokens"], 155)

    def test_unknown_retry_keeps_reported_sum_but_total_is_unknown(self):
        result = sum_token_usage([model_token_usage({}, complete=False), model_token_usage(USAGE)])
        self.assertFalse(result["complete"])
        self.assertIsNone(result["total_tokens"])
        self.assertEqual(result["reported_total_tokens"], 155)
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["attempts_without_complete_usage"], 1)

    def test_terminal_usage_does_not_double_count_message_copies(self):
        events = [
            {"type": "assistant", "message": {"id": "m1", "model": "kimi-test", "usage": {"input_tokens": 100, "output_tokens": 30}}},
            {"type": "result", "modelUsage": USAGE, "is_error": False},
        ]
        usage, complete = reported_usage(events)
        self.assertEqual(usage, USAGE)
        self.assertTrue(complete)

    def test_partial_stream_deduplicates_cumulative_usage_by_message_id(self):
        events = [
            {"type": "assistant", "message": {"id": "m1", "model": "kimi-test", "usage": {"input_tokens": 12, "output_tokens": 3}}},
            {"type": "assistant", "message": {"id": "m1", "model": "kimi-test", "usage": {"input_tokens": 12, "output_tokens": 8}}},
        ]
        usage, complete = reported_usage(events)
        self.assertFalse(complete)
        self.assertEqual(usage["kimi-test"]["inputTokens"], 12)
        self.assertEqual(usage["kimi-test"]["outputTokens"], 8)

    def test_timeout_retains_partial_usage_without_writing_response_files(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            root = Path(temporary)
            env = root / ".env"
            env.write_text("KIMI_API_KEY=test-key\n", encoding="utf-8")
            connection = Connection(Path("claude.exe"), env, "https://example.test", "kimi-test", timeout_seconds=1)
            stdout = json.dumps({"type": "assistant", "message": {
                "id": "m1", "model": "kimi-test", "usage": {"input_tokens": 12, "output_tokens": 8}}}).encode()
            error = subprocess.TimeoutExpired([], 1, output=stdout)
            with patch("connection.subprocess.run", side_effect=error):
                with self.assertRaises(CallError) as raised:
                    connection.call([{"type": "text", "text": "request"}], "prompt", root / "runtime")
            self.assertEqual(raised.exception.model_usage["kimi-test"]["outputTokens"], 8)
            self.assertFalse(raised.exception.usage_complete)
            self.assertEqual([p for p in (root / "runtime").rglob("*") if p.is_file()], [])

    def test_invalid_json_attempt_is_included_in_successful_slot_total(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            root = Path(temporary)
            source = root / "turn_01.stream.jsonl"
            source.write_text(json.dumps({"type": "assistant", "message": {"content": [
                {"type": "thinking", "thinking": "", "signature": "old"}]}}) + "\n", encoding="utf-8")
            events = read_events(source)
            position = slots(events)[0]
            completion = {"task_id": root.name, "turn_file": source.name,
                          "generation_type": "kimi_simulated_thinking",
                          "slots": [{"slot_id": position["slot_id"], "thinking": "模拟说明" * 20}]}
            responses = [{"result": "invalid JSON", "modelUsage": USAGE, "wall_seconds": 0.1},
                         {"result": json.dumps(completion), "modelUsage": USAGE, "wall_seconds": 0.1}]
            connection = Connection(Path("claude.exe"), Path(".env"), "https://example.test", "kimi-test")
            with patch.object(Connection, "call", side_effect=responses), patch("run.time.sleep"), patch("run.log"):
                result = run.generate_slot(source, events, position, connection, "prompt", root / "runtime", 1)
            self.assertEqual(result["token_usage"]["total_tokens"], 310)
            self.assertEqual(result["token_usage"]["attempts"], 2)
            self.assertEqual([a["status"] for a in result["attempt_usage"]], ["failed", "success"])

    def test_empty_task_has_zero_generation_tokens(self):
        result = sum_token_usage([])
        self.assertEqual(result["total_tokens"], 0)
        self.assertEqual(result["attempts"], 0)
        self.assertTrue(result["complete"])

    def test_generator_sends_original_length_reference_and_actual_output_limit(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            root = Path(temporary)
            source = root / "turn_01.stream.jsonl"
            events = [
                {"type": "system", "subtype": "init", "tools": ["Read", "Bash"]},
                {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 1450},
                {"type": "assistant", "thinking_duration_ms": 20000, "message": {"content": [
                    {"type": "thinking", "thinking": "", "signature": "old"}]}},
                {"type": "assistant", "message": {"content": [{"type": "text", "text": "fixed action"}]}},
            ]
            source.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
            position = slots(events)[0]
            completion = {"task_id": root.name, "turn_file": source.name,
                          "generation_type": "kimi_simulated_thinking",
                          "slots": [{"slot_id": position["slot_id"], "thinking": "模拟说明" * 20}]}
            connection = Connection(Path("claude.exe"), Path(".env"), "https://example.test", "kimi-test",
                                    max_output_tokens=1024)
            response = {"result": json.dumps(completion), "modelUsage": USAGE, "wall_seconds": 0.1}
            with patch.object(Connection, "call", return_value=response) as call, patch("run.log"):
                generated = run.generate_slot(source, events, position, connection, "prompt", root / "runtime", 0)
            payload = json.loads(call.call_args.args[0][0]["text"])
            self.assertEqual(payload, generated["visible_context"])
            self.assertEqual(payload["slots"][0]["original_thinking"]["estimated_tokens"], 1450)
            self.assertEqual(payload["generation_limits"]["max_output_tokens"], 1024)
            self.assertTrue(payload["generation_limits"]["reference_exceeds_output_limit"])
            self.assertEqual(generated["token_usage"]["total_tokens"], 155)


if __name__ == "__main__":
    unittest.main()
