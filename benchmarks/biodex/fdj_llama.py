"""OpenAI-compatible llama.cpp transport for the official FDJ model interface."""

import json
import math
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

FDJ_EXTRACTION_PREFIX = "You are a helpful assistant. Your task is to perform an operation on a "
FDJ_EXTRACTION_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "fdj_extraction",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"output": {}},
            "required": ["output"],
            "additionalProperties": False,
        },
    },
}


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

    def _complete(self, messages, options):
        payload = {**options, "model": self.name, "messages": [_message_dict(message) for message in messages]}
        # The pinned FDJ extraction parser indexes answer["output"]. JSON mode
        # alone allows well-formed responses that omit that required field.
        first = payload["messages"][0] if payload["messages"] else {}
        if (
            payload.get("response_format") == {"type": "json_object"}
            and first.get("role") == "system"
            and isinstance(first.get("content"), str)
            and first["content"].startswith(FDJ_EXTRACTION_PREFIX)
        ):
            payload["response_format"] = FDJ_EXTRACTION_FORMAT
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
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty text")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise RuntimeError("The Llama chat server returned an incomplete chat completion.") from None

        with self._lock:
            self._prompt_tokens += prompt_tokens
            self._completion_tokens += completion_tokens

        logprobs = _verdict_logprobs(content, choice.get("logprobs")) if options.get("logprobs") else None
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(role=message.get("role", "assistant"), content=content), logprobs=logprobs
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
            }
