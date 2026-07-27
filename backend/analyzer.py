"""Prompt anti-pattern analyzer."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None  # type: ignore

from indexer import CodebaseIndexer


class PromptAnalyzer:
    """Detect structural anti-patterns in developer prompts."""

    def __init__(self, indexer: Optional[CodebaseIndexer] = None) -> None:
        self.indexer = indexer
        self._enc = None
        if tiktoken is not None:
            try:
                self._enc = tiktoken.encoding_for_model("gpt-4o")
            except KeyError:
                self._enc = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Return token count for *text* using the gpt-4o encoding."""
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text))
        # Approximate fallback (~4 chars/token) if tiktoken is missing
        return max(1, len(text) // 4)

    def analyze(
        self, prompt: str, intent: Optional[str] = None
    ) -> Dict[str, Any]:
        """Analyze *prompt* and return score, issues, and token_count."""
        issues: List[Dict[str, str]] = []
        prompt_lower = (prompt or "").lower()
        token_count = self.count_tokens(prompt)

        # --- AMBIGUOUS_OUTPUT (High) ---
        format_markers = (
            "json",
            "xml",
            "schema",
            "format:",
            "output format",
            "return format",
            "structured",
            "response format",
            "as a dict",
            "as a list",
            "```json",
            "yaml",
            "markdown table",
        )
        if not any(m in prompt_lower for m in format_markers):
            issues.append(
                {
                    "pattern": "AMBIGUOUS_OUTPUT",
                    "severity": "High",
                    "message": (
                        "No mention of JSON, XML, schema, or output format. "
                        "The model may return free-form text that is hard to parse."
                    ),
                }
            )

        # --- MISSING_CONTEXT (High) ---
        if intent and self.indexer is not None:
            try:
                hits = self.indexer.search(intent, top_k=3)
            except Exception:  # noqa: BLE001
                hits = []
            if hits:
                referenced = 0
                for hit in hits:
                    name = (hit.get("name") or "").lower()
                    file_path = (hit.get("file") or "").lower()
                    # Match short name segment (e.g. authenticate from UserService.authenticate)
                    short_name = name.split(".")[-1] if name else ""
                    if name and name in prompt_lower:
                        referenced += 1
                    elif short_name and len(short_name) > 3 and short_name in prompt_lower:
                        referenced += 1
                    elif file_path and file_path in prompt_lower:
                        referenced += 1
                if referenced == 0:
                    names = ", ".join(
                        h.get("name") or h.get("file") or "?" for h in hits[:3]
                    )
                    issues.append(
                        {
                            "pattern": "MISSING_CONTEXT",
                            "severity": "High",
                            "message": (
                                "Intent was provided but the prompt does not reference "
                                f"relevant code (top matches: {names})."
                            ),
                        }
                    )

        # --- VERBOSE_SYSTEM (Medium) ---
        if token_count > 500:
            issues.append(
                {
                    "pattern": "VERBOSE_SYSTEM",
                    "severity": "Medium",
                    "message": (
                        f"Prompt is {token_count} tokens (> 500). "
                        "Consider trimming fluff and redundant examples."
                    ),
                }
            )

        # --- NO_CONSTRAINTS (Medium) ---
        constraint_markers = (
            "max_tokens",
            "max tokens",
            "maximum length",
            "max length",
            "be concise",
            "be brief",
            "briefly",
            "keep it short",
            "no more than",
            "at most",
            "limit",
            "word limit",
            "token limit",
            "max ",
            "under ",
            "within ",
        )
        if not any(m in prompt_lower for m in constraint_markers):
            issues.append(
                {
                    "pattern": "NO_CONSTRAINTS",
                    "severity": "Medium",
                    "message": (
                        "No length limit, max_tokens, or brevity instruction found. "
                        "Outputs may be longer (and costlier) than needed."
                    ),
                }
            )

        # --- FEW_SHOT_BLOAT (Low) ---
        example_patterns = [
            r"example\s*\d+",
            r"ex\s*\d+\s*:",
            r"few[- ]shot",
        ]
        example_count = 0
        for pat in example_patterns:
            example_count += len(re.findall(pat, prompt_lower))
        # Also count "Example:" style headers
        example_count += len(re.findall(r"(?:^|\n)\s*example\s*[:.]", prompt_lower))
        if example_count > 3:
            issues.append(
                {
                    "pattern": "FEW_SHOT_BLOAT",
                    "severity": "Low",
                    "message": (
                        f"Detected ~{example_count} example markers. "
                        "More than 3 examples often wastes tokens; keep 0–1 best ones."
                    ),
                }
            )

        # --- UNSTRUCTURED (High) ---
        asks_for_code_or_data = any(
            kw in prompt_lower
            for kw in (
                "code",
                "function",
                "class",
                "test",
                "pytest",
                "unit test",
                "api",
                "json",
                "data",
                "schema",
                "implement",
                "generate",
                "write",
                "return",
                "output",
                "response",
            )
        )
        structure_markers = (
            "json",
            "xml",
            "schema",
            "format",
            "structure",
            "keys:",
            "fields:",
            "template",
            "```",
            "bullet",
            "numbered list",
            "table",
            "yaml",
        )
        has_structure = any(m in prompt_lower for m in structure_markers)
        if asks_for_code_or_data and not has_structure:
            issues.append(
                {
                    "pattern": "UNSTRUCTURED",
                    "severity": "High",
                    "message": (
                        "Prompt asks for code/data but does not specify an output "
                        "structure (schema, keys, template, etc.)."
                    ),
                }
            )

        score = 10.0
        for issue in issues:
            sev = issue["severity"]
            if sev == "High":
                score -= 2.0
            elif sev == "Medium":
                score -= 1.0
            else:
                score -= 0.5
        score = max(0.0, min(10.0, score))

        return {
            "score": score,
            "issues": issues,
            "token_count": token_count,
        }
