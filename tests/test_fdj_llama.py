"""Offline tests of the FDJ Llama chat completion adapter."""

import importlib.util
import json
import math
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "biodex"
SPEC = importlib.util.spec_from_file_location("fdj_llama_test", BENCHMARK / "fdj_llama.py")
fdj_llama = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fdj_llama)


@contextmanager
def completion_server(responder):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), payload))
            status, result = responder(payload)
            response = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def completion(content, logprobs=None, finish_reason="stop"):
    return {
        "choices": [{
            "message": {"role": "assistant", "content": content},
            "logprobs": logprobs, "finish_reason": finish_reason,
        }],
        "usage": {"prompt_tokens": 14, "completion_tokens": 1},
    }


class TestFDJLlama(unittest.TestCase):
    def test_preflight_and_variant_probabilities(self):
        def respond(payload):
            if payload.get("logprobs"):
                first = {
                    "token": " YES",
                    "logprob": math.log(0.6),
                    "top_logprobs": [
                        {"token": "Yes", "logprob": math.log(0.2)},
                        {"token": "No", "logprob": math.log(0.1)},
                    ],
                }
                return 200, completion(" YES", {"content": [first]})
            return 200, completion('{"ok":true}')

        with completion_server(respond) as (url, requests):
            model = fdj_llama.LlamaModel("test-llama", url, api_key="test-credential")
            model.preflight()
            response = model.forward(
                [[{"role": "user", "content": "Verdict?"}]], logprobs=True, top_logprobs=5, seed=7
            )[0]

        probs = {item.token: math.exp(item.logprob) for item in response.choices[0].logprobs.content[0].top_logprobs}
        self.assertAlmostEqual(probs["Yes"], 0.8)
        self.assertAlmostEqual(probs["No"], 0.1)
        self.assertEqual(model.usage()["total_tokens"], 45)
        self.assertEqual(model.usage()["cache_misses"], 3)
        self.assertEqual([item[:2] for item in requests], [("/v1/chat/completions", "Bearer test-credential")] * 3)
        self.assertEqual(requests[1][2]["response_format"], {"type": "json_object"})
        self.assertEqual(requests[2][2]["max_tokens"], 1)
        self.assertEqual(requests[2][2]["top_logprobs"], 5)
        self.assertEqual(requests[2][2]["seed"], 7)

    def test_message_objects_and_parallel_results_keep_input_order(self):
        def respond(payload):
            return 200, completion(payload["messages"][-1]["content"])

        with completion_server(respond) as (url, requests):
            model = fdj_llama.LlamaModel("test-llama", url, workers=2)
            response = model.forward(
                [
                    [SimpleNamespace(role="assistant", content="Earlier"), {"role": "user", "content": "first"}],
                    [{"role": "user", "content": "second"}],
                ],
                batch_size=2,
                timeout=15,
            )
        self.assertEqual([result.choices[0].message.content for result in response], ["first", "second"])
        first = next(payload for _, _, payload in requests if payload["messages"][-1]["content"] == "first")
        self.assertEqual(first["messages"][0], {"role": "assistant", "content": "Earlier"})
        self.assertNotIn("timeout", first)
        self.assertEqual(model.usage()["total_tokens"], 30)

    def test_official_feature_extraction_requires_the_output_field(self):
        with completion_server(lambda _payload: (200, completion('{"output":["finding"]}'))) as (url, requests):
            model = fdj_llama.LlamaModel("test-llama", url)
            response = model.forward(
                [
                    [
                        {"role": "system", "content": fdj_llama.FDJ_EXTRACTION_PREFIX + "patient_description."},
                        {"role": "user", "content": "Extract findings."},
                    ]
                ],
                response_format={"type": "json_object"},
            )[0]
        self.assertEqual(json.loads(response.choices[0].message.content), {"output": ["finding"]})
        response_format = requests[0][2]["response_format"]
        self.assertEqual(response_format["type"], "json_object")
        self.assertEqual(response_format["schema"]["required"], ["output"])

    def test_extraction_bounds_follow_declared_output_type_for_nonempty_operations(self):
        system = {"role": "system", "content": fdj_llama.FDJ_EXTRACTION_PREFIX + "patient_description."}
        template = "Operation to do:\n{}\n--------------------------------\nRespond in JSON, containing a feild called output that has the format {}."
        messages = [
            [system, {"role": "user", "content": template.format(operation, output_type)}]
            for operation, output_type in (("Extract findings", "List[str]"), ("Summarize", "str"), ("", "List[str]"))
        ]

        def respond(payload):
            output = payload["response_format"]["schema"]["properties"]["output"]
            return 200, completion(json.dumps({"output": ["finding"] if output.get("type") == "array" else "finding"}))

        with completion_server(respond) as (url, requests):
            model = fdj_llama.LlamaModel("test-llama", url)
            model.forward(messages, response_format={"type": "json_object"})

        extracted = [payload["response_format"]["schema"]["properties"]["output"] for _, _, payload in requests]
        self.assertEqual(extracted[0]["type"], "array")
        self.assertEqual(extracted[0]["maxItems"], 24)
        self.assertEqual(extracted[0]["items"]["maxLength"], 160)
        self.assertEqual(extracted[1], {"type": "string", "maxLength": 512})
        self.assertEqual(extracted[2], {})

    def test_fdj_design_constrains_fields_without_changing_the_prompts(self):
        overview = (BENCHMARK / "fdj_paper_feature_prompt.txt").read_text(encoding="utf-8").replace(
            "{additional_instructions}", "Generate at most 1 new features."
        )
        operation = "Provide a description of the operation that needs to be performed on reaction."
        detail = '''Let's use the following rule: Explain the feature for each column.
        {"feature_for_patient_description": <HIGH-LEVEL DISCUSSION>
         "feature_for_reaction": <HIGH-LEVEL DISCUSSION>}'''
        system = {"role": "system", "content": "  I have a list of articles and a list of reactions."}
        conversations = [
            [system, {"role": "user", "content": "  " + prompt}]
            for prompt in (overview, operation, detail)
        ]
        json_mode = {"type": "json_object"}

        def respond(payload):
            schema = payload.get("response_format", {}).get("schema", {})
            properties = schema.get("properties", {})
            answer = {key: ({"finding": "Extract the described condition."} if key == "features" else "str")
                      for key in properties}
            return 200, completion(json.dumps(answer))

        with completion_server(respond) as (url, requests):
            model = fdj_llama.LlamaModel("test-llama", url)
            model.forward(conversations, response_format=json_mode)
            model.forward([conversations[0]])

        payloads = [request[2] for request in requests]
        self.assertEqual([payload["messages"] for payload in payloads], [*conversations, conversations[0]])
        self.assertTrue(all(payload["response_format"]["type"] == "json_object" for payload in payloads[:3]))
        overview_schema = payloads[0]["response_format"]["schema"]
        self.assertEqual(overview_schema["required"], ["features"])
        self.assertEqual(overview_schema["properties"]["features"]["additionalProperties"]["type"], "string")
        operation_schema = payloads[1]["response_format"]["schema"]
        self.assertEqual(operation_schema["required"], ["task_description", "output_format"])
        self.assertEqual(operation_schema["properties"]["task_description"]["maxLength"], 256)
        self.assertEqual(operation_schema["properties"]["output_format"]["maxLength"], 64)
        self.assertEqual(payloads[2]["response_format"]["schema"]["required"],
                         ["feature_for_patient_description", "feature_for_reaction"])
        self.assertNotIn("response_format", payloads[3])

    def test_fdj_operation_retries_truncated_answer_using_a_fresh_request(self):
        valid = '{"task_description":"Extract a condition.","output_format":"list[str]"}'

        def respond(payload):
            if "Close the JSON object" in payload["messages"][-1]["content"]:
                return 200, completion(valid)
            return 200, completion('{"task_description":"unfinished', finish_reason="length")

        messages = [
            {"role": "system", "content": "I have a list of articles and reactions."},
            {"role": "user", "content": "Provide a description of the operation that needs to be performed on reaction."},
        ]
        with completion_server(respond) as (url, requests):
            model = fdj_llama.LlamaModel("test-llama", url)
            result = model.forward([messages], response_format={"type": "json_object"})[0]

        self.assertEqual(result.choices[0].message.content, valid)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0][2]["messages"], messages)
        self.assertEqual(requests[0][2]["response_format"], requests[1][2]["response_format"])
        self.assertEqual(model.usage()["structured_retries"], 1)
        self.assertEqual(model.usage()["structured_failures"], 0)
        self.assertEqual(model.usage()["cache_misses"], 2)

    def test_fdj_design_rejects_a_well_formed_object_with_missing_fields(self):
        messages = [
            {"role": "system", "content": "I have a list of articles and reactions."},
            {"role": "user", "content": "Provide a description of the operation that needs to be performed on reaction."},
        ]
        with completion_server(lambda _: (200, completion('{"output_format":"str"}'))) as (url, requests):
            model = fdj_llama.LlamaModel("test-llama", url)
            with self.assertRaisesRegex(fdj_llama.FDJStructuredOutputError, "after two requests"):
                model.forward([messages], response_format={"type": "json_object"})

        self.assertEqual(len(requests), 2)
        self.assertEqual(model.usage()["structured_failures"], 1)

    def test_fdj_extraction_failure_preserves_successful_rows(self):
        system = {"role": "system", "content": fdj_llama.FDJ_EXTRACTION_PREFIX + "patient_description."}

        def respond(payload):
            if payload["messages"][-1]["content"].startswith("first"):
                return 200, completion("{}")
            return 200, completion('{"output":"finding"}')

        with completion_server(respond) as (url, requests):
            model = fdj_llama.LlamaModel("test-llama", url, workers=2)
            failed, success = model.forward(
                [[system, {"role": "user", "content": value}] for value in ("first", "second")],
                response_format={"type": "json_object"},
            )

        self.assertTrue(failed.structured_output_failed)
        self.assertFalse(hasattr(failed, "choices"))
        self.assertEqual(json.loads(success.choices[0].message.content), {"output": "finding"})
        self.assertEqual(len(requests), 3)

    def test_missing_or_malformed_verdict_and_http_errors_fail_materially(self):
        malformed = (
            (200, completion("Yes")),
            (200, completion("Maybe", {"content": [{"token": "Maybe", "logprob": 0, "top_logprobs": []}]})),
            (503, {"error": "internal"}),
        )
        for result in malformed:
            with (
                self.subTest(result=result),
                completion_server(lambda _payload: result) as (url, _),
                self.assertRaisesRegex(RuntimeError, "log probabilities|HTTP 503"),
            ):
                model = fdj_llama.LlamaModel("test-llama", url)
                model.forward([[{"role": "user", "content": "Verdict?"}]], logprobs=True)


if __name__ == "__main__":
    unittest.main()
