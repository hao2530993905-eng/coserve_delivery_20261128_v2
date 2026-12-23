"""Small standard-library OpenAI-compatible Chat Completions client."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

from connection import read_env


def create_tls_context(ca_bundle: str | None = None) -> ssl.SSLContext:
    """Keep TLS verification enabled and supplement embedded Python's missing CA store."""
    context = ssl.create_default_context()
    if ca_bundle:
        context.load_verify_locations(cafile=ca_bundle)
    else:
        try:
            import certifi
        except ImportError:
            if context.cert_store_stats()["x509_ca"] == 0:
                raise ValueError("Python has no trusted CA certificates. Install certifi with this Python, "
                                 "or set OPENAI_CA_BUNDLE to a trusted PEM CA bundle.") from None
        else:
            context.load_verify_locations(cafile=certifi.where())
    return context


class OpenAICallError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False, usage: dict | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.usage = usage


@dataclass(frozen=True)
class OpenAIConnection:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout: int = 600
    max_output_tokens: int | None = None
    reasoning_effort: str = ""
    response_format: str = "json_object"
    token_limit_field: str = "max_completion_tokens"
    extra_body: dict = field(default_factory=dict)
    ca_bundle: str | None = None

    @classmethod
    def from_env(cls, path: Path, *, model: str | None = None, base_url: str | None = None,
                 timeout: int = 600, max_output_tokens: int | None = None):
        values = {**os.environ, **(read_env(path) if path.is_file() else {})}
        key = values.get("OPENAI_API_KEY", "").strip()
        selected_model = model or values.get("OPENAI_MODEL", "").strip()
        endpoint = (base_url or values.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        if not key or key.startswith(("YOUR_", "REPLACE_")):
            raise ValueError(f"Set OPENAI_API_KEY in {path} or the process environment")
        if not selected_model or selected_model.startswith(("YOUR_", "REPLACE_")):
            raise ValueError(f"Set OPENAI_MODEL in {path}, or pass --model")
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("OPENAI_BASE_URL must be an HTTP(S) API base URL without credentials/query/fragment")
        token_field = values.get("OPENAI_TOKEN_LIMIT_FIELD", "max_completion_tokens")
        if token_field not in ("max_completion_tokens", "max_tokens"):
            raise ValueError("OPENAI_TOKEN_LIMIT_FIELD must be max_completion_tokens or max_tokens")
        response_format = values.get("OPENAI_RESPONSE_FORMAT", "json_object")
        if response_format not in ("json_object", "text"):
            raise ValueError("OPENAI_RESPONSE_FORMAT must be json_object or text")
        extra = json.loads(values.get("OPENAI_EXTRA_BODY", "{}") or "{}")
        forbidden = {"messages", "model", "stream", "tools", "tool_choice", "functions", "function_call",
                     "max_tokens", "max_completion_tokens", "response_format", "n"}
        if not isinstance(extra, dict) or forbidden.intersection(extra):
            raise ValueError("OPENAI_EXTRA_BODY must be an object without routing, tools, output-limit, or response-format fields")
        if max_output_tokens is not None and max_output_tokens < 0:
            raise ValueError("max_output_tokens must be nonnegative or None")
        ca_bundle = (values.get("OPENAI_CA_BUNDLE") or values.get("SSL_CERT_FILE")
                     or values.get("REQUESTS_CA_BUNDLE"))
        if ca_bundle:
            ca_path = Path(ca_bundle).expanduser()
            if not ca_path.is_absolute():
                ca_path = path.resolve().parent / ca_path
            if not ca_path.is_file():
                raise ValueError(f"CA certificate bundle not found: {ca_path}")
            ca_bundle = str(ca_path.resolve())
        return cls(key, endpoint, selected_model, timeout, max_output_tokens or None,
                   values.get("OPENAI_REASONING_EFFORT", "").strip(), response_format, token_field, extra, ca_bundle)

    def settings(self) -> dict:
        """Persist request settings; never persist the key."""
        return {"base_url": self.base_url, "model": self.model, "timeout": self.timeout,
                "max_output_tokens": self.max_output_tokens, "reasoning_effort": self.reasoning_effort,
                "response_format": self.response_format, "token_limit_field": self.token_limit_field,
                "extra_body": self.extra_body, "ca_bundle": self.ca_bundle}

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def call(self, prompt: str, content: list[dict]) -> dict:
        body = {**self.extra_body, "model": self.model, "stream": False,
                "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": content}]}
        if self.max_output_tokens:
            body[self.token_limit_field] = self.max_output_tokens
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            self.endpoint, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"})
        started = time.monotonic()
        context = create_tls_context(self.ca_bundle) if self.endpoint.startswith("https://") else None
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=context) as response:
                raw = json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").replace(self.api_key, "<redacted>")
            raise OpenAICallError(f"HTTP {error.code}: {detail[:1400]}",
                                  retryable=error.code in (408, 409, 429) or error.code >= 500) from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as error:
            detail = str(error).replace(self.api_key, "<redacted>")
            certificate_failure = isinstance(getattr(error, "reason", error), ssl.SSLCertVerificationError)
            hint = " Check OPENAI_CA_BUNDLE and the server certificate chain." if certificate_failure else ""
            raise OpenAICallError(f"OpenAI connection failed: {detail}{hint}",
                                  retryable=not certificate_failure) from None
        except (ValueError, UnicodeError) as error:
            raise OpenAICallError("The API returned invalid JSON", retryable=True) from None
        if not isinstance(raw, dict) or not raw.get("choices"):
            raise OpenAICallError("The API returned no Chat Completions choices", retryable=True,
                                  usage=raw.get("usage") if isinstance(raw, dict) else None)
        choice = raw["choices"][0]
        if choice.get("finish_reason") != "stop":
            advice = ("Remove or increase --max-output-tokens if the response hit that limit."
                      if self.max_output_tokens else "The API may have reached its own output or context limit.")
            raise OpenAICallError(f"Incomplete completion: finish_reason={choice.get('finish_reason')}; "
                                  + advice, usage=raw.get("usage"))
        message = choice.get("message", {})
        text = message.get("content")
        if message.get("refusal") or not isinstance(text, str) or not text.strip():
            raise OpenAICallError("The API returned a refusal or empty visible content", usage=raw.get("usage"))
        # Only visible JSON text is accepted. Provider reasoning_content is never used as an annotation.
        return {"text": text, "response_model": raw.get("model"), "response_id": raw.get("id"),
                "usage": raw.get("usage"), "wall_seconds": round(time.monotonic() - started, 3)}


def usage_total(attempts: list[dict]) -> dict:
    """Count provider-reported usage; reasoning tokens are already part of completion_tokens."""
    usages = [item.get("usage") for item in attempts]
    known = all(isinstance(item, dict) and type(item.get("prompt_tokens")) is int
                and type(item.get("completion_tokens")) is int for item in usages)
    reported = [item for item in usages if isinstance(item, dict)]
    prompt = sum(item.get("prompt_tokens", 0) or 0 for item in reported)
    completion = sum(item.get("completion_tokens", 0) or 0 for item in reported)
    reasoning = [item.get("completion_tokens_details", {}).get("reasoning_tokens") for item in reported]
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "reasoning_tokens": sum(reasoning) if known and all(type(v) is int for v in reasoning) else None,
            "reported_total_tokens": prompt + completion, "total_tokens": prompt + completion if known else None,
            "complete": known, "attempts": len(attempts)}
