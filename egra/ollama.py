from __future__ import annotations

import json
from urllib.error import URLError
from urllib.request import Request, urlopen


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, endpoint: str, payload: dict) -> dict:
        request = Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Could not reach Ollama at {self.base_url}: {exc}") from exc

    def chat(
        self,
        model: str,
        system: str,
        prompt: str,
        json_mode: bool = False,
        max_tokens: int = 320,
        json_schema: dict | None = None,
    ) -> str:
        payload = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "temperature": 0,
                "num_predict": max_tokens,
                "num_ctx": 4096,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema
        elif json_mode:
            payload["format"] = "json"
        result = self._post("/api/chat", payload)
        return result.get("message", {}).get("content", "").strip()

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        result = self._post("/api/embed", {"model": model, "input": texts})
        embeddings = result.get("embeddings")
        if not embeddings:
            raise OllamaError(f"Ollama model {model!r} returned no embeddings")
        return embeddings

