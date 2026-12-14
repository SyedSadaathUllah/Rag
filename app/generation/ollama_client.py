from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Iterator

import httpx


@dataclass(slots=True)
class OllamaGenerationResult:
    text: str
    model: str
    model_load_ms: float | None = None
    prompt_eval_ms: float | None = None
    time_to_first_token_ms: float | None = None
    generation_ms: float | None = None
    tokens_per_second: float | None = None
    eval_count: int | None = None


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable, times out, or the model is unavailable."""


class OllamaClient:
    """Local Ollama REST client supporting streaming, keep-alive, and latency metrics."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        *,
        timeout_s: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/version", timeout=3.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=5.0)
            resp.raise_for_status()
            return resp.json().get("models", [])
        except httpx.HTTPError as exc:
            raise OllamaError(f"Failed to connect to Ollama at {self.base_url}: {exc}") from exc

    def has_model(self, model_name: str) -> bool:
        models = self.list_models()
        names = {m.get("name", "") for m in models}
        return model_name in names or f"{model_name}:latest" in names

    def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        context_size: int = 4096,
        max_tokens: int = 256,
        temperature: float = 0.1,
        num_threads: int = 4,
        keep_alive: str = "10m",
        think: bool = False,
    ) -> OllamaGenerationResult:
        chunks: list[str] = []
        final_meta: dict[str, Any] = {}
        t_start = time.perf_counter()
        ttft_ms: float | None = None

        for event in self.stream_chat(
            model=model,
            messages=messages,
            context_size=context_size,
            max_tokens=max_tokens,
            temperature=temperature,
            num_threads=num_threads,
            keep_alive=keep_alive,
            think=think,
        ):
            if event["type"] == "token":
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                chunks.append(event["content"])
            elif event["type"] == "done":
                final_meta = event["metrics"]

        total_gen_ms = (time.perf_counter() - t_start) * 1000.0
        return OllamaGenerationResult(
            text="".join(chunks).strip(),
            model=model,
            model_load_ms=final_meta.get("model_load_ms"),
            prompt_eval_ms=final_meta.get("prompt_eval_ms"),
            time_to_first_token_ms=ttft_ms,
            generation_ms=final_meta.get("generation_ms") or total_gen_ms,
            tokens_per_second=final_meta.get("tokens_per_second"),
            eval_count=final_meta.get("eval_count"),
        )

    def stream_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        context_size: int = 4096,
        max_tokens: int = 256,
        temperature: float = 0.1,
        num_threads: int = 4,
        keep_alive: str = "10m",
        think: bool = False,
    ) -> Iterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": think,
            "keep_alive": keep_alive,
            "options": {
                "num_ctx": context_size,
                "num_predict": max_tokens,
                "temperature": temperature,
                "num_thread": num_threads,
            },
        }

        t_start = time.perf_counter()
        ttft_ms: float | None = None

        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_s,
            ) as resp:
                if resp.status_code == 404:
                    raise OllamaError(
                        f"Ollama model '{model}' is not installed. Run: ollama pull {model}"
                    )
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="ignore")
                    raise OllamaError(f"Ollama error ({resp.status_code}): {body}")

                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    msg = data.get("message") or {}
                    token = msg.get("content", "")
                    if token:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        yield {"type": "token", "content": token}

                    if data.get("done"):
                        load_ns = data.get("load_duration")
                        prompt_ns = data.get("prompt_eval_duration")
                        eval_ns = data.get("eval_duration")
                        eval_count = data.get("eval_count")

                        gen_ms = eval_ns / 1e6 if eval_ns else (time.perf_counter() - t_start) * 1000.0
                        tps = (
                            (eval_count / (eval_ns / 1e9))
                            if eval_count and eval_ns and eval_ns > 0
                            else None
                        )
                        yield {
                            "type": "done",
                            "metrics": {
                                "model_load_ms": round(load_ns / 1e6, 2) if load_ns is not None else None,
                                "prompt_eval_ms": round(prompt_ns / 1e6, 2) if prompt_ns is not None else None,
                                "time_to_first_token_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                                "generation_ms": round(gen_ms, 2),
                                "tokens_per_second": round(tps, 2) if tps is not None else None,
                                "eval_count": eval_count,
                            },
                        }
        except httpx.TimeoutException as exc:
            raise OllamaError(f"Ollama request timed out after {self.timeout_s}s") from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Failed to communicate with Ollama at {self.base_url}: {exc}") from exc
