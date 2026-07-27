"""Prompt rewriter powered by NVIDIA NIM."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None  # type: ignore

from openai import AsyncOpenAI, APIStatusError, RateLimitError

from analyzer import PromptAnalyzer
from indexer import CodebaseIndexer

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv(
    "NVIDIA_MODEL", "meta/llama-3.1-405b-instruct"
)
FALLBACK_MODEL = "nvidia/nemotron-3-super-120b-a12b"
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
MAX_RETRIES = 3


class PromptOptimizer:
    """Rewrite prompts to be token-efficient and codebase-aware."""

    def __init__(
        self,
        indexer: CodebaseIndexer,
        analyzer: Optional[PromptAnalyzer] = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.indexer = indexer
        self.analyzer = analyzer or PromptAnalyzer(indexer)
        self.model = model
        self._enc = None
        if tiktoken is not None:
            try:
                self._enc = tiktoken.encoding_for_model("gpt-4o")
            except KeyError:
                self._enc = tiktoken.get_encoding("cl100k_base")
        self._client: Optional[AsyncOpenAI] = None

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text))
        return max(1, len(text) // 4)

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

    async def _chat_with_retry(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 2000,
        model: Optional[str] = None,
    ) -> str:
        """Call NVIDIA NIM with exponential backoff on 429."""
        import asyncio

        client = self._get_client()
        use_model = model or self.model
        last_error: Optional[Exception] = None

        for attempt in range(MAX_RETRIES):
            try:
                response = await client.chat.completions.create(
                    model=use_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = response.choices[0].message.content or ""
                return content.strip()
            except RateLimitError as exc:
                last_error = exc
                wait = 2 ** attempt
                logger.warning(
                    "NVIDIA NIM rate limited (attempt %d/%d). Retrying in %ds: %s",
                    attempt + 1,
                    MAX_RETRIES,
                    wait,
                    exc,
                )
                await asyncio.sleep(wait)
            except APIStatusError as exc:
                last_error = exc
                if exc.status_code == 429:
                    wait = 2 ** attempt
                    logger.warning(
                        "NVIDIA NIM 429 (attempt %d/%d). Retrying in %ds",
                        attempt + 1,
                        MAX_RETRIES,
                        wait,
                    )
                    await asyncio.sleep(wait)
                    continue
                # Model unavailable — try fallback once
                if exc.status_code in (404, 400) and use_model != FALLBACK_MODEL:
                    logger.warning(
                        "Model %s failed (%s). Falling back to %s",
                        use_model,
                        exc.status_code,
                        FALLBACK_MODEL,
                    )
                    use_model = FALLBACK_MODEL
                    continue
                logger.error("NVIDIA NIM API error: %s", exc)
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.error("NVIDIA NIM call failed: %s", exc)
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise

        raise RuntimeError(
            f"NVIDIA NIM request failed after {MAX_RETRIES} retries: {last_error}"
        )

    def _format_issues(self, analysis: Dict[str, Any]) -> str:
        issues = analysis.get("issues") or []
        if not issues:
            return "None detected."
        lines = []
        for issue in issues:
            lines.append(
                f"- [{issue.get('severity', '?')}] {issue.get('pattern', '?')}: "
                f"{issue.get('message', '')}"
            )
        return "\n".join(lines)

    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        if not chunks:
            return "(No relevant code chunks found in the index.)"
        blocks = ["=== Relevant Code Context ==="]
        for chunk in chunks:
            file_path = chunk.get("file", "?")
            line_start = chunk.get("line_start", "?")
            name = chunk.get("name", "")
            doc = chunk.get("document", "")
            # Prefer a compact signature-style header + snippet
            header = f"[{file_path}:{line_start}] {name}"
            blocks.append(header)
            # Use metadata signature if available inside document
            # Truncate very long documents for the optimization prompt
            snippet = doc
            if len(snippet) > 1200:
                snippet = snippet[:1200] + "\n... (truncated)"
            blocks.append(snippet)
            blocks.append("")
        return "\n".join(blocks)

    def _build_optimization_prompt(
        self,
        original_prompt: str,
        analysis: Dict[str, Any],
        context: str,
    ) -> str:
        return f"""You are an expert prompt engineer. Rewrite the user's prompt to be:
- Token-efficient (remove fluff, use structured output)
- Context-aware (reference the provided code signatures)
- Single-shot effective (no iteration needed)

RULES:
1. Use structured output (JSON/XML) with explicit schema
2. Add constraints: max length, specific format
3. Reference exact function/class names from the code context
4. Remove redundant examples; keep 0-1 best ones
5. Be concise: every sentence must earn its tokens
6. If the task involves code, include relevant type signatures

ISSUES IN ORIGINAL PROMPT:
{self._format_issues(analysis)}

RELEVANT CODEBASE CONTEXT:
{context}

ORIGINAL PROMPT:
{original_prompt}

Return ONLY the optimized prompt. No explanation. No markdown code fences around the prompt itself."""

    def _strip_fences(self, text: str) -> str:
        """Remove accidental markdown code fences from the model output."""
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.split("\n")
            # drop first fence line
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            stripped = "\n".join(lines).strip()
        return stripped

    async def optimize(
        self,
        original_prompt: str,
        intent: str,
        repo_path: str,
    ) -> Dict[str, Any]:
        """Analyze, retrieve context, and rewrite *original_prompt*."""
        # Ensure repo is indexed (idempotent upsert)
        if not self.indexer.is_indexed(repo_path):
            self.indexer.index_repository(repo_path)

        analysis = self.analyzer.analyze(original_prompt, intent=intent or None)
        search_query = intent.strip() if intent and intent.strip() else original_prompt
        code_chunks = self.indexer.search(search_query, top_k=5)
        formatted_context = self._format_context(code_chunks)
        optimization_prompt = self._build_optimization_prompt(
            original_prompt, analysis, formatted_context
        )

        optimized_raw = await self._chat_with_retry(
            messages=[{"role": "user", "content": optimization_prompt}],
            temperature=0.2,
            max_tokens=2000,
        )
        optimized_prompt = self._strip_fences(optimized_raw)
        optimized_tokens = self._count_tokens(optimized_prompt)

        return {
            "original": original_prompt,
            "optimized": optimized_prompt,
            "analysis": analysis,
            "context_used": [
                {
                    "name": c.get("name", ""),
                    "file": c.get("file", ""),
                    "type": c.get("type", ""),
                    "line_start": c.get("line_start", 0),
                    "line_end": c.get("line_end", 0),
                }
                for c in code_chunks
            ],
            "original_tokens": analysis.get("token_count", 0),
            "optimized_tokens": optimized_tokens,
        }
