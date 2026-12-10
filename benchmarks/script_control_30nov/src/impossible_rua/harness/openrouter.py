"""Multimodal OpenRouter backend with strict cost ledger, caching, and reasoning echo."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError


def load_openrouter_key() -> str:
    """Load OPENROUTER_API_KEY from env, local .env, or sibling project .env (never prints key)."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[3] / ".env",
        Path("/home/ubuntu/project/.env"),
    ]
    for p in candidates:
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line.startswith("OPENROUTER_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env files.")


class BudgetLedger:
    """Append-only JSONL spend ledger enforcing a hard USD ceiling."""

    def __init__(self, ledger_path: Path, max_budget_usd: float) -> None:
        self.path = ledger_path
        self.max_budget_usd = float(max_budget_usd)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._spent = self._read_existing()

    def _read_existing(self) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text().splitlines():
            if line.strip():
                try:
                    total += float(json.loads(line).get("cost_usd", 0.0) or 0.0)
                except Exception:  # noqa: BLE001
                    pass
        return total

    @property
    def spent_usd(self) -> float:
        return self._spent

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_budget_usd - self._spent)

    def check_budget(self) -> None:
        if self._spent >= self.max_budget_usd:
            raise RuntimeError(
                f"Budget ceiling reached: spent ${self._spent:.4f} >= cap ${self.max_budget_usd:.4f} ({self.path})"
            )

    def record(self, entry: dict[str, Any]) -> None:
        cost = float(entry.get("cost_usd", 0.0) or 0.0)
        self._spent += cost
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")


class OpenRouterClient:
    """Thin wrapper over OpenRouter Chat Completions supporting multimodal images, tools, reasoning, and caching."""

    def __init__(
        self,
        model: str,
        *,
        reasoning_effort: str = "medium",
        max_tokens: int = 8192,
        ledger: BudgetLedger | None = None,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.ledger = ledger
        key = load_openrouter_key()
        self._client = OpenAI(
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            max_retries=0,
            timeout=180.0,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        session_id: str,
        run_tag: str = "",
    ) -> dict[str, Any]:
        if self.ledger is not None:
            self.ledger.check_budget()

        extra_body: dict[str, Any] = {
            "reasoning": {"effort": self.reasoning_effort},
            "plugins": [{"id": "context-compression", "enabled": False}],
            "provider": {"require_parameters": True},
            "session_id": session_id,
        }
        if self.model.startswith("anthropic/"):
            extra_body["cache_control"] = {"type": "ephemeral"}

        last_err: Exception | None = None
        for attempt in range(5):
            try:
                req_kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": self.max_tokens,
                    "extra_body": extra_body,
                }
                if tools:
                    req_kwargs["tools"] = tools
                    req_kwargs["tool_choice"] = "auto"
                raw = self._client.chat.completions.create(**req_kwargs)
                d = raw.model_dump()
                if "error" in d and d["error"]:
                    raise RuntimeError(f"OpenRouter error body: {d['error']}")
                choice = d["choices"][0]
                msg = choice["message"]
                usage = d.get("usage") or {}
                cost = float(usage.get("cost") or 0.0)
                provider = d.get("provider") or ""
                if self.ledger is not None:
                    self.ledger.record(
                        {
                            "ts": time.time(),
                            "run_tag": run_tag,
                            "model": self.model,
                            "provider": provider,
                            "cost_usd": cost,
                            "prompt_tokens": usage.get("prompt_tokens", 0),
                            "completion_tokens": usage.get("completion_tokens", 0),
                            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                        }
                    )
                return {
                    "message": msg,
                    "finish_reason": choice.get("finish_reason"),
                    "provider": provider,
                    "usage": usage,
                    "cost_usd": cost,
                    "generation_id": d.get("id", ""),
                }
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                last_err = exc
                time.sleep(min(20.0, 1.5 * (2**attempt)))
            except Exception as exc:
                last_err = exc
                # Retry transient HTTP 5xx/empty choices once
                if attempt < 2 and ("502" in str(exc) or "503" in str(exc) or "empty" in str(exc).lower()):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"OpenRouter request failed after retries: {last_err}")
