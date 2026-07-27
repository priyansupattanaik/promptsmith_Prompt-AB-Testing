"""A/B evaluation engine: quality + cost comparison via NVIDIA NIM."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI, APIStatusError, RateLimitError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv(
    "NVIDIA_MODEL", "meta/llama-3.1-405b-instruct"
)
FALLBACK_MODEL = "nvidia/nemotron-3-super-120b-a12b"
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
MAX_RETRIES = 3

# Approximate Llama 3.1 405B pricing (for cost estimation demos)
INPUT_COST_PER_1K = 0.0015
OUTPUT_COST_PER_1K = 0.006


class EvalEngine:
    """Run original vs optimized prompts and judge quality + cost."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        self._client: Optional[AsyncOpenAI] = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            api_key = os.environ.get("NVIDIA_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "NVIDIA_API_KEY environment variable is not set. "
                    "Get a free key at https://build.nvidia.com"
                )
            self._client = AsyncOpenAI(
                base_url=NIM_BASE_URL,
                api_key=api_key,
            )
        return self._client

    async def _complete(
        self,
        system_or_prompt: str,
        user_message: str,
        temperature: float = 0.3,
        max_tokens: int = 1500,
        model: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Call NIM and return (content, metrics dict)."""
        client = self._get_client()
        use_model = model or self.model
        last_error: Optional[Exception] = None

        messages = [
            {"role": "system", "content": system_or_prompt},
            {"role": "user", "content": user_message},
        ]

        for attempt in range(MAX_RETRIES):
            try:
                t0 = time.perf_counter()
                response = await client.chat.completions.create(
                    model=use_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = (response.choices[0].message.content or "").strip()
                usage = response.usage
                input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                output_tokens = getattr(usage, "completion_tokens", 0) or 0
                cost = (
                    (input_tokens / 1000.0) * INPUT_COST_PER_1K
                    + (output_tokens / 1000.0) * OUTPUT_COST_PER_1K
                )
                return content, {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "latency_ms": round(latency_ms, 2),
                    "cost_usd": round(cost, 6),
                    "model": use_model,
                }
            except RateLimitError as exc:
                last_error = exc
                wait = 2 ** attempt
                logger.warning(
                    "Rate limited on evaluate (attempt %d/%d), wait %ds",
                    attempt + 1,
                    MAX_RETRIES,
                    wait,
                )
                await asyncio.sleep(wait)
            except APIStatusError as exc:
                last_error = exc
                if exc.status_code == 429:
                    wait = 2 ** attempt
                    logger.warning("429 on evaluate, wait %ds", wait)
                    await asyncio.sleep(wait)
                    continue
                if exc.status_code in (404, 400) and use_model != FALLBACK_MODEL:
                    logger.warning(
                        "Model %s failed; falling back to %s",
                        use_model,
                        FALLBACK_MODEL,
                    )
                    use_model = FALLBACK_MODEL
                    continue
                logger.error("NIM API error during evaluate: %s", exc)
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.error("Evaluate call failed: %s", exc)
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise

        raise RuntimeError(
            f"NVIDIA NIM evaluate failed after {MAX_RETRIES} retries: {last_error}"
        )

    def _parse_judge_json(self, raw: str) -> Dict[str, Any]:
        """Extract judge JSON from model output, tolerating fences/extra text."""
        text = raw.strip()
        # Strip markdown fences
        if text.startswith("```"):
            lines = text.split("\n")
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", text)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return {
            "score": 5.0,
            "reasoning": f"Could not parse judge response: {raw[:300]}",
            "winner": "optimized",
        }

    async def evaluate(
        self,
        original_prompt: str,
        optimized_prompt: str,
        test_input: str,
    ) -> Dict[str, Any]:
        """Run both prompts with the same test input and compare."""
        # Run A and B sequentially to stay within free-tier RPM limits
        original_output, original_metrics = await self._complete(
            system_or_prompt=original_prompt,
            user_message=test_input,
        )
        optimized_output, optimized_metrics = await self._complete(
            system_or_prompt=optimized_prompt,
            user_message=test_input,
        )

        judge_prompt = f"""Compare two LLM outputs for the same task. Score the OPTIMIZED output (0-10) relative to the ORIGINAL on:
- Accuracy: Did it correctly fulfill the task?
- Conciseness: Was it appropriately brief without missing detail?
- Structure: Was the output parseable and well-formatted?

Task: {test_input}

ORIGINAL OUTPUT:
{original_output}

OPTIMIZED OUTPUT:
{optimized_output}

Return ONLY valid JSON: {{"score": float, "reasoning": "string", "winner": "original" | "optimized"}}"""

        judge_raw, judge_metrics = await self._complete(
            system_or_prompt=(
                "You are a strict evaluation judge. Respond with valid JSON only."
            ),
            user_message=judge_prompt,
            temperature=0.1,
            max_tokens=500,
        )
        judgment = self._parse_judge_json(judge_raw)

        orig_cost = original_metrics["cost_usd"]
        opt_cost = optimized_metrics["cost_usd"]
        orig_total = original_metrics["total_tokens"]
        opt_total = optimized_metrics["total_tokens"]

        if orig_cost > 0:
            cost_savings_pct = round(((orig_cost - opt_cost) / orig_cost) * 100, 2)
        else:
            cost_savings_pct = 0.0

        if orig_total > 0:
            token_savings_pct = round(
                ((orig_total - opt_total) / orig_total) * 100, 2
            )
        else:
            token_savings_pct = 0.0

        # Also compare prompt-only token efficiency if we only care about input
        orig_in = original_metrics["input_tokens"]
        opt_in = optimized_metrics["input_tokens"]
        if orig_in > 0:
            input_token_savings_pct = round(
                ((orig_in - opt_in) / orig_in) * 100, 2
            )
        else:
            input_token_savings_pct = 0.0

        return {
            "original": {
                "output": original_output,
                **original_metrics,
            },
            "optimized": {
                "output": optimized_output,
                **optimized_metrics,
            },
            "judgment": {
                "score": float(judgment.get("score", 5.0)),
                "reasoning": judgment.get("reasoning", ""),
                "winner": judgment.get("winner", "optimized"),
            },
            "savings": {
                "cost_usd_original": orig_cost,
                "cost_usd_optimized": opt_cost,
                "cost_savings_pct": cost_savings_pct,
                "token_savings_pct": token_savings_pct,
                "input_token_savings_pct": input_token_savings_pct,
            },
            "judge_usage": judge_metrics,
        }
