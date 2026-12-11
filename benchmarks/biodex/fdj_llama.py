"""OpenAI-compatible llama.cpp transport for the official FDJ model interface."""

import json
import math
import re
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

FDJ_EXTRACTION_PREFIX = "You are a helpful assistant. Your task is to perform an operation on a "
FDJ_DESIGN_PREFIX = "I have a list of "
FDJ_DETAIL_PREFIX = "Let's use the following rule:"


class FDJStructuredOutputError(RuntimeError):
    """The local model did not produce the requested FDJ JSON object."""


def _object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


FDJ_EXTRACTION_SCHEMA = _object_schema({"output": {}})
FDJ_TEXT_OUTPUT_SCHEMA = _object_schema({"output": {"type": "string", "maxLength": 512}})
FDJ_TEXT_LIST_OUTPUT_SCHEMA = _object_schema({
    "output": {"type": "array", "maxItems": 24, "items": {"type": "string", "maxLength": 160}},
})
FDJ_DESIGN_SCHEMAS = {
    "Design a feature that is useful for deciding if the join condition is satisfied.": _object_schema(
        {"features": {"type": "object", "additionalProperties": {"type": "string", "maxLength": 360}}}
    ),
    "Provide a description of the operation that needs to be performed on ": _object_schema(
        {
            "task_description": {"type": "string", "minLength": 1, "maxLength": 256},
            "output_format": {"type": "string", "minLength": 1, "maxLength": 64},
        }
    ),
}


def _fdj_extraction_schema(prompt):
    _, operation_marker, extraction = prompt.rpartition("Operation to do:")
    operation = extraction.partition("--------------------------------")[0].strip()
    _, type_marker, output = extraction.rpartition("called output that has the format ")
    if not (operation_marker and operation and type_marker):
        return FDJ_EXTRACTION_SCHEMA
    output_type = output.partition("\n")[0].strip().removesuffix(".").strip("`'\"")
    output_type = "".join(output_type.casefold().split())
    if output_type in ("str", "string"):
        return FDJ_TEXT_OUTPUT_SCHEMA
    if output_type in ("list[str]", "list[string]", "listofstrings", "arrayofstrings"):
        return FDJ_TEXT_LIST_OUTPUT_SCHEMA
    return FDJ_EXTRACTION_SCHEMA


def _fdj_json_schema(messages):
    if not messages or messages[0].get("role") != "system":
        return None
    system = messages[0].get("content")
    if not isinstance(system, str):
        return None
    system = system.lstrip()
    user = messages[-1].get("content")
    if system.startswith(FDJ_EXTRACTION_PREFIX):
        return _fdj_extraction_schema(user) if isinstance(user, str) else FDJ_EXTRACTION_SCHEMA
    if (
        not system.startswith(FDJ_DESIGN_PREFIX)
        or messages[-1].get("role") != "user"
        or not isinstance(user, str)
    ):
        return None
    user = user.lstrip()
    if user.startswith(FDJ_DETAIL_PREFIX):
        fields = re.findall(r'"(feature_for_[^"\n]+)"\s*:\s*<HIGH-LEVEL DISCUSSION', user)
        if len(set(fields)) == 2:
            return _object_schema({field: {"type": "string", "maxLength": 360} for field in fields})
    for prefix, schema in FDJ_DESIGN_SCHEMAS.items():
        if user.startswith(prefix):
            return schema
    return None


def _matches_fdj_schema(value, schema):
    if not schema or schema is True:
        return schema is not False
    if schema["type"] == "string":
        minimum = schema.get("minLength", 0)
        return isinstance(value, str) and len(value.strip()) >= minimum and len(value) <= schema["maxLength"]
    if schema["type"] == "array":
        return isinstance(value, list) and len(value) <= schema["maxItems"] and all(
            _matches_fdj_schema(item, schema["items"]) for item in value
        )
    if not isinstance(value, dict) or not set(schema.get("required", ())) <= value.keys():
        return False
    properties = schema.get("properties", {})
    additional = schema.get("additionalProperties", False)
    return all(_matches_fdj_schema(item, properties.get(key, additional)) for key, item in value.items())


def _fdj_retry_instruction(schema):
    fields = schema["properties"]
    if "task_description" in fields:
        return "Write one short extraction instruction for the requested input and a Python type hint."
    if "features" in fields:
        return "Use one short sentence for each feature description."
    if "output" in fields:
        return "Extract only the requested values from the given source. Keep each value brief."
    return "Write one short extraction description for each input field."


def _message_dict(message):
    if isinstance(message, Mapping):
        return dict(message)
    return {"role": message.role, "content": message.content}


def _verdict_logprobs(content, logprobs):
    """Give FDJ canonical first-token labels without inventing missing probabilities."""
    labels = {"yes": "Yes", "no": "No"}
    verdict = content.strip().casefold()
    try:
        first = logprobs["content"][0]
        chosen = first["token"].strip().casefold()
        if verdict not in labels or chosen != verdict:
            raise ValueError("expected one Yes/No token")
        alternatives = {item["token"]: item["logprob"] for item in first["top_logprobs"]}
        alternatives[first["token"]] = first["logprob"]
        grouped = {}
        for token, score in alternatives.items():
            spelling = token.strip().casefold()
            if spelling in labels:
                if not math.isfinite(score):
                    raise ValueError("invalid Yes/No log probability")
                grouped.setdefault(labels[spelling], []).append(score)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        raise RuntimeError("Llama did not return a single Yes/No verdict with first-token log probabilities.") from None

    normalized = []
    for label, scores in grouped.items():
        best = max(scores)
        combined = best + math.log(sum(math.exp(score - best) for score in scores))
        normalized.append(SimpleNamespace(token=label, logprob=combined))
    return SimpleNamespace(content=[SimpleNamespace(token=labels[verdict], top_logprobs=normalized)])


class LlamaModel:
    """Request chat completions and expose the response fields FDJ consumes."""

    def __init__(self, model: str, base_url: str, api_key: str | None = None, workers: int = 1, timeout: float = 120.0):
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use an HTTP(S) Llama API base URL without credentials, query, or fragment.")
        if not model.strip():
            raise ValueError("Specify the Llama model ID exposed by the server.")
        if workers < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Llama workers and request timeout must be positive.")
        self.name = model
        self.timeout = timeout
        self.workers = workers
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._lock = threading.Lock()
        self._requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._structured_retries = 0
        self._structured_failures = 0

    def _complete(self, messages, options):
        payload = {**options, "model": self.name, "messages": [_message_dict(message) for message in messages]}
        schema = _fdj_json_schema(payload["messages"]) if payload.get("response_format") == {"type": "json_object"} else None
        if schema is None:
            result = self._request_completion(payload)
            if not result.choices[0].message.content.strip():
                raise RuntimeError("The Llama chat server returned an incomplete chat completion.")
            return result

        payload["response_format"] = {"type": "json_object", "schema": schema}
        payload.setdefault("max_tokens", 768)
        result = self._request_completion(payload)
        if self._valid_fdj_completion(result, schema):
            return result

        with self._lock:
            self._structured_retries += 1
        last = payload["messages"][-1]
        payload["messages"][-1] = {
            **last,
            "content": f"{last['content']}\n\n{_fdj_retry_instruction(schema)} Close the JSON object and stop.",
        }
        result = self._request_completion(payload)
        if self._valid_fdj_completion(result, schema):
            return result

        with self._lock:
            self._structured_failures += 1
        if "output" in schema["properties"]:
            # FDJ consumes failed extraction rows as missing values. Preserve
            # the rest of a batch and keep the invalid JSON away from its parser.
            return SimpleNamespace(usage=result.usage, structured_output_failed=True)
        fields = ", ".join(schema["required"])
        raise FDJStructuredOutputError(f"Llama did not complete the FDJ JSON fields {fields} after two requests.")

    @staticmethod
    def _valid_fdj_completion(result, schema):
        choice = result.choices[0]
        if choice.finish_reason == "length":
            return False
        try:
            return _matches_fdj_schema(json.loads(choice.message.content), schema)
        except json.JSONDecodeError:
            return False

    def _request_completion(self, payload):
        request = Request(self._endpoint, data=json.dumps(payload).encode("utf-8"), headers=self._headers)
        with self._lock:
            self._requests += 1
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as error:
            raise RuntimeError(
                f"Llama chat server returned HTTP {error.code}. Check the model and server settings."
            ) from None
        except OSError:
            raise RuntimeError(
                "Could not complete a request to the Llama chat server. Check its address and timeout."
            ) from None
        except ValueError:
            raise RuntimeError("The Llama chat server returned an invalid JSON response.") from None

        try:
            choice = data["choices"][0]
            message = choice["message"]
            content = message["content"]
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            if not isinstance(content, str):
                raise ValueError("expected text")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise RuntimeError("The Llama chat server returned an incomplete chat completion.") from None

        with self._lock:
            self._prompt_tokens += prompt_tokens
            self._completion_tokens += completion_tokens

        logprobs = _verdict_logprobs(content, choice.get("logprobs")) if payload.get("logprobs") else None
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(role=message.get("role", "assistant"), content=content),
                    logprobs=logprobs, finish_reason=choice.get("finish_reason"),
                )
            ],
            usage=usage,
        )

    def forward(self, messages, batch_size=50, **options):
        if batch_size < 1:
            raise ValueError("Llama batch size must be positive.")
        # The runner's local request timeout governs even the upstream requests
        # with shorter timeouts tuned for hosted models.
        options.pop("timeout", None)
        if options.get("logprobs"):
            options.setdefault("max_tokens", 1)
        if not messages:
            return []
        if len(messages) == 1:
            return [self._complete(messages[0], options)]
        with ThreadPoolExecutor(max_workers=min(self.workers, batch_size, len(messages))) as pool:
            return list(pool.map(partial(self._complete, options=options), messages))

    def preflight(self):
        self.forward(
            [[{"role": "user", "content": "Is two plus two equal to four? Answer only Yes or No."}]],
            logprobs=True,
            top_logprobs=5,
            temperature=0,
        )
        result = self.forward(
            [[{"role": "user", "content": 'Return exactly this JSON object: {"ok":true}'}]],
            response_format={"type": "json_object"},
            max_tokens=32,
            temperature=0,
        )[0]
        try:
            parsed = json.loads(result.choices[0].message.content)
            if not isinstance(parsed, dict):
                raise ValueError("not an object")
        except ValueError:
            raise RuntimeError("The Llama server did not produce a JSON object in JSON mode.") from None

    def usage(self):
        with self._lock:
            return {
                "model": self.name,
                "total_prompt_tokens": self._prompt_tokens,
                "total_completion_tokens": self._completion_tokens,
                "total_tokens": self._prompt_tokens + self._completion_tokens,
                "total_cost": 0.0,
                "cache_hits": 0,
                "cache_misses": self._requests,
                "structured_retries": self._structured_retries,
                "structured_failures": self._structured_failures,
            }
