"""Check Opus provenance, causal boundaries, GPT wire format and resumable publication."""
import copy
from dataclasses import replace
import io
import json
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import subprocess
import tarfile
import tempfile
from threading import Thread
from types import SimpleNamespace
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openai_connection import OpenAICallError, OpenAIConnection, create_tls_context, usage_total
from opus55_trajectory import (GENERATION_TYPE, ImageStore, SampleRef, digest, identify_opus55,
                               parse_completion, request_for_slot, set_thinking,
                               slots, split_thinking, validate, verify)
import run_opus55 as runner


def fixture():
    return {"id": "hard100-test", "messages": [
        {"role": "system", "content": "CAD instructions"},
        {"role": "user", "content": "Make a window"},
        {"role": "assistant", "content": "<think>\nORIGINAL_SUMMARY\n</think>\n\nInspect geometry",
         "reasoning_content": "ORIGINAL_SUMMARY", "tool_calls": [{"id": "toolu_test_1", "type": "function",
             "function": {"name": "Bash", "arguments": '{"command":"inspect"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_test_1", "content": "FIRST_OBSERVATION <image>"},
        {"role": "assistant", "content": "\n  Build window", "reasoning_content": "", "tool_calls": [
            {"id": "toolu_test_2", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"build"}'}}]},
        {"role": "tool", "tool_call_id": "toolu_test_2", "content": "FUTURE_OBSERVATION <image>"},
        {"role": "assistant", "content": "FUTURE_FINAL_ANSWER", "reasoning_content": ""}],
        "tools": [{"type": "function", "function": {"name": "Bash"}}],
        "images": ["images/train2_opus55/hard100-test/first.png", "images/train2_opus55/hard100-test/future.png"]}


def completion(payload, text="当前执行位置的模拟任务分析"):
    return {"task_id": payload["task_id"], "slot_id": payload["slot"]["slot_id"],
            "generation_type": GENERATION_TYPE, "is_original_reasoning": False, "thinking": text}


class OpusAdapterTests(unittest.TestCase):
    def test_fill_and_verify_never_add_message_fields(self):
        source = fixture()
        position = slots(source)[0]
        output = copy.deepcopy(source)
        set_thinking(output, position, "replacement")
        output["messages"][position["message_index"]]["simulation"] = {"extra": True}
        with self.assertRaisesRegex(ValueError, "field names changed"):
            verify(source, output, [position])
        missing = copy.deepcopy(source)
        del missing["messages"][position["message_index"]]["content"]
        before = copy.deepcopy(missing)
        with self.assertRaisesRegex(ValueError, "content field"):
            set_thinking(missing, position, "replacement")
        self.assertEqual(missing, before)

    def test_clean_inline_only_rows_keep_exact_suffix_and_empty_tool_call_format(self):
        source = fixture()
        for message in source["messages"]:
            message.pop("reasoning_content", None)
        source["messages"][4]["content"] = ""
        source["messages"][6]["content"] = "<think>\nold\n</think>\n\n  Final answer  \n"
        for mode in ("all", "missing", "summaries"):
            with self.subTest(mode=mode):
                positions = slots(source, mode)
                output = copy.deepcopy(source)
                expected = copy.deepcopy(source)
                for position in positions:
                    set_thinking(output, position, "expanded text")
                    i = position["message_index"]
                    suffix = {2: "\n\nInspect geometry", 4: "", 6: "\n\n  Final answer  \n"}[i]
                    expected["messages"][i]["content"] = "<think>\nexpanded text\n</think>" + suffix
                self.assertEqual(output, expected)
                verify(source, output, positions)
        output["messages"][2]["content"] = output["messages"][2]["content"].replace("\n\n", "\n")
        with self.assertRaisesRegex(ValueError, "Action text changed"):
            verify(source, output, positions)

    def test_context_excludes_current_result_future_messages_and_images(self):
        record = fixture()
        validate(record)
        first, paths = request_for_slot(record, slots(record)[0], depends_on_previous=True)
        text = json.dumps(first)
        self.assertIn("ORIGINAL_SUMMARY", text)
        self.assertNotIn("FIRST_OBSERVATION", text)
        self.assertNotIn("FUTURE_", text)
        self.assertEqual(paths, [])
        second, paths = request_for_slot(record, slots(record)[1], depends_on_previous=True)
        self.assertIn("FIRST_OBSERVATION", json.dumps(second))
        self.assertNotIn("FUTURE_", json.dumps(second))
        self.assertEqual(paths, record["images"][:1])
        self.assertNotIn("<image>", json.dumps(second))

    def test_target_modes_and_two_reasoning_representations_preserve_action_whitespace(self):
        source = fixture()
        self.assertEqual(len(slots(source, "summaries")), 1)
        self.assertEqual(len(slots(source, "missing")), 2)
        output = copy.deepcopy(source)
        for position in slots(source):
            set_thinking(output, position, "新的说明")
        self.assertEqual(verify(source, output, slots(source))["filled_positions"], 3)
        self.assertEqual(split_thinking(output["messages"][4])[1], "\n  Build window")
        output["messages"][3]["content"] = "changed observation"
        with self.assertRaisesRegex(ValueError, "Non-target"):
            verify(source, output, slots(source))

    def test_imageless_tool_ids_are_package_heuristic_and_minimax_is_excluded(self):
        record = fixture()
        self.assertEqual(identify_opus55(record), "images/train2_opus55")
        record["images"] = []
        self.assertIn("heuristic", identify_opus55(record))
        record["messages"][2]["tool_calls"][0]["id"] = "call_function_minimax"
        self.assertIsNone(identify_opus55(record))

    def test_mismatched_summary_or_image_mapping_is_rejected(self):
        record = fixture()
        record["messages"][2]["reasoning_content"] = "not the inline summary"
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate(record)
        record = fixture()
        record["images"] = []
        with self.assertRaisesRegex(ValueError, "count"):
            validate(record)

    def test_completion_requires_matching_identity_and_synthetic_provenance(self):
        payload, _ = request_for_slot(fixture(), slots(fixture())[0], depends_on_previous=True)
        value = completion(payload)
        self.assertEqual(parse_completion(json.dumps(value), "hard100-test", "message_2"), value["thinking"])
        for field, invalid in [("is_original_reasoning", True), ("slot_id", "another"), ("thinking", "")]:
            wrong = {**value, field: invalid}
            with self.assertRaises(ValueError):
                parse_completion(json.dumps(wrong), "hard100-test", "message_2")

    def test_tar_images_are_read_without_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = fixture()["images"][0]
            data = b"test-image-bytes"
            archive = root / "images.tar"
            with tarfile.open(archive, "w") as stream:
                info = tarfile.TarInfo(image)
                info.size = len(data)
                stream.addfile(info, io.BytesIO(data))
            store = ImageStore(root, archive)
            store.require(image)
            self.assertEqual(store.read(image), data)
            blocks, metadata = store.content([image])
            self.assertTrue(blocks[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(metadata[0]["sha256"], digest(data))
            self.assertFalse((root / "images").exists())


class OpusRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.json"
        self.original = fixture()
        self.raw = json.dumps(self.original).encode()
        self.source.write_bytes(self.raw)
        for image in self.original["images"]:
            path = self.root / image
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"image " + image.encode())
        self.ref = SampleRef(self.source, 1, 0, len(self.raw), digest(self.raw), self.original["id"], "images/train2_opus55")
        self.images = ImageStore(self.root, None)
        self.connection = OpenAIConnection("test-secret", "http://example.test/v1", "gpt-test")
        self.args = SimpleNamespace(output=self.root / "output", target="all", no_resume=False,
                                    depend_on_previous_thinking=True, retries=0, max_context_characters=0)
        self.calls = []

    def fake_call(self, prompt, content):
        payload = json.loads(content[0]["text"])
        self.calls.append(payload)
        return {"text": json.dumps(completion(payload, "GENERATED_" + payload["slot"]["slot_id"])),
                "response_model": "gpt-test", "response_id": "resp-test", "wall_seconds": 0.01,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                          "completion_tokens_details": {"reasoning_tokens": 2}}}

    def test_dependent_history_resume_and_training_format_are_preserved(self):
        with patch.object(OpenAIConnection, "call", side_effect=self.fake_call), patch.object(runner, "log"):
            target = runner.process_sample(self.ref, self.connection, "prompt", self.images, self.args)
            self.assertEqual(len(self.calls), 3)
            self.assertIn("GENERATED_message_2", json.dumps(self.calls[1]))
            second = runner.process_sample(self.ref, self.connection, "prompt", self.images, self.args)
            self.assertEqual(len(self.calls), 3, "Resume should call no generation API")
            self.assertEqual(target, second)
        output = json.loads((target / "sample.jsonl").read_text(encoding="utf-8"))
        verify(self.original, output, slots(self.original))
        self.assertEqual(self.source.read_bytes(), self.raw)
        metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        self.assertNotIn("test-secret", json.dumps(metadata))
        self.assertEqual(metadata["usage"]["total_tokens"], 45)
        self.assertEqual(metadata["positions"][0]["original_summary"], "ORIGINAL_SUMMARY")

    def test_failed_task_keeps_only_checkpoints_then_resumes(self):
        def fail_second(prompt, content):
            if len(self.calls) == 1:
                raise OpenAICallError("temporary failure")
            return self.fake_call(prompt, content)
        with patch.object(OpenAIConnection, "call", side_effect=fail_second), patch.object(runner, "log"):
            with self.assertRaisesRegex(RuntimeError, "temporary failure"):
                runner.process_sample(self.ref, self.connection, "prompt", self.images, self.args)
        self.assertFalse((self.args.output / "tasks").exists())
        self.assertEqual(len(list(self.args.output.rglob("message_2.json"))), 1)
        with patch.object(OpenAIConnection, "call", side_effect=self.fake_call), patch.object(runner, "log"):
            runner.process_sample(self.ref, self.connection, "prompt", self.images, self.args)
        self.assertEqual(len(self.calls), 3)

    def test_independent_mode_does_not_include_new_generated_history(self):
        self.args.depend_on_previous_thinking = False
        with patch.object(OpenAIConnection, "call", side_effect=self.fake_call), patch.object(runner, "log"):
            runner.process_sample(self.ref, self.connection, "prompt", self.images, self.args)
        self.assertNotIn("GENERATED_", json.dumps(self.calls[1]))

    def test_source_mutation_prevents_completed_publication(self):
        def mutate(prompt, content):
            result = self.fake_call(prompt, content)
            self.source.write_bytes(b"{}")
            return result
        with patch.object(OpenAIConnection, "call", side_effect=mutate), patch.object(runner, "log"):
            with self.assertRaisesRegex(ValueError, "changed"):
                runner.process_sample(self.ref, self.connection, "prompt", self.images, self.args)
        self.assertFalse((self.args.output / "tasks").exists())


class OpenAIWireTests(unittest.TestCase):
    def test_tls_context_loads_trusted_cas_and_keeps_hostname_verification(self):
        context = create_tls_context()
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)

    def test_certificate_failure_is_not_retried(self):
        connection = OpenAIConnection("test-secret", "https://example.test/v1", "gpt-test")
        failure = urllib.error.URLError(ssl.SSLCertVerificationError(1, "issuer not trusted"))
        with patch("openai_connection.urllib.request.urlopen", side_effect=failure):
            with self.assertRaises(OpenAICallError) as caught:
                connection.call("Return JSON", [{"type": "text", "text": "test"}])
        self.assertFalse(caught.exception.retryable)
        self.assertNotIn("test-secret", str(caught.exception))

    def test_unified_cli_against_local_endpoint_exports_then_resumes_without_api(self):
        observed = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                payload = json.loads(body["messages"][1]["content"][0]["text"])
                observed.append(payload)
                data = json.dumps({"id": "mock", "model": "gpt-mock", "choices": [{
                    "finish_reason": "stop", "message": {"content": json.dumps(completion(payload))}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                record = fixture()
                for message in record["messages"]:
                    message.pop("reasoning_content", None)
                record["messages"][4]["content"] = ""
                source = root / "sample.json"
                source.write_text(json.dumps(record), encoding="utf-8")
                for image in record["images"]:
                    path = root / image
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"mock-image")
                env = root / "mock.env"
                env.write_text(f"OPENAI_API_KEY=mock-key\nOPENAI_MODEL=gpt-mock\n"
                               f"OPENAI_BASE_URL=http://127.0.0.1:{server.server_port}/v1\n", encoding="utf-8")
                command = [sys.executable, "-X", "utf8", str(Path(runner.__file__).with_name("run.py")),
                           "--format", "opus55", "--input", str(source), "--env-file", str(env),
                           "--output", str(root / "out")]
                for _ in range(2):
                    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=20)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(len(observed), 3)
                merged = root / "out" / "opus55_with_thinking.jsonl"
                output = json.loads(merged.read_text(encoding="utf-8"))
                self.assertEqual(json.loads(merged.with_suffix(".json").read_bytes()), output)
                self.assertNotIn("reasoning_content", json.dumps(output))
                verify(record, output, slots(record))
                report = json.loads((root / "out" / "last_run.json").read_text(encoding="utf-8"))
                self.assertEqual(report["failures"], {})
                self.assertEqual(len(report["successful_samples"]), 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)

    def test_local_http_wire_and_usage(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, self.headers.get("Authorization"), body))
                response = {"id": "test-id", "model": "gpt-response", "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"ok":true}',
                     "reasoning_content": "PRIVATE_PROVIDER_FIELD_MUST_NOT_BE_USED"}}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 4,
                              "completion_tokens_details": {"reasoning_tokens": 3}}}
                data = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = OpenAIConnection("unit-secret", f"http://127.0.0.1:{server.server_port}/v1", "gpt-test")
            result = connection.call("Return JSON", [{"type": "text", "text": "context"}])
            replace(connection, max_output_tokens=16384).call("Return JSON", [{"type": "text", "text": "context"}])
            replace(connection, max_output_tokens=2048, token_limit_field="max_tokens").call(
                "Return JSON", [{"type": "text", "text": "context"}])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
        path, authorization, body = received[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(authorization, "Bearer unit-secret")
        self.assertNotIn("max_completion_tokens", body)
        self.assertNotIn("max_tokens", body)
        self.assertEqual(received[1][2]["max_completion_tokens"], 16384)
        self.assertNotIn("max_tokens", received[1][2])
        self.assertEqual(received[2][2]["max_tokens"], 2048)
        self.assertNotIn("max_completion_tokens", received[2][2])
        self.assertNotIn("tools", body)
        self.assertNotIn("temperature", body)
        self.assertNotIn("reasoning_effort", body)
        self.assertEqual(result["text"], '{"ok":true}')
        self.assertNotIn("PRIVATE_PROVIDER", json.dumps(result))
        total = usage_total([{"usage": result["usage"]}])
        self.assertEqual(total["total_tokens"], 12)
        self.assertEqual(total["reasoning_tokens"], 3)

    def test_configuration_placeholders_and_extra_body_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.env"
            path.write_text("OPENAI_API_KEY=YOUR_API_KEY\nOPENAI_MODEL=YOUR_MODEL\n")
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                OpenAIConnection.from_env(path)
            path.write_text('OPENAI_API_KEY=test\nOPENAI_MODEL=gpt-test\nOPENAI_EXTRA_BODY={"tools":[]}\n')
            with self.assertRaisesRegex(ValueError, "EXTRA_BODY"):
                OpenAIConnection.from_env(path)

    def test_unknown_usage_is_not_reported_as_complete(self):
        total = usage_total([{"usage": None}, {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}])
        self.assertIsNone(total["total_tokens"])
        self.assertEqual(total["reported_total_tokens"], 15)


if __name__ == "__main__":
    unittest.main()
