"""PromptSmith Streamlit dashboard."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "180"))

st.set_page_config(
    page_title="PromptSmith",
    page_icon="⚒️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .severity-high {
        background: #fee2e2; color: #991b1b;
        padding: 2px 8px; border-radius: 6px; font-weight: 600; font-size: 0.85rem;
    }
    .severity-medium {
        background: #fef3c7; color: #92400e;
        padding: 2px 8px; border-radius: 6px; font-weight: 600; font-size: 0.85rem;
    }
    .severity-low {
        background: #d1fae5; color: #065f46;
        padding: 2px 8px; border-radius: 6px; font-weight: 600; font-size: 0.85rem;
    }
    .metric-card {
        background: #f8fafc; border: 1px solid #e2e8f0;
        border-radius: 10px; padding: 1rem; margin-bottom: 0.5rem;
    }
    div[data-testid="stMetricValue"] { font-size: 1.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def severity_badge(severity: str) -> str:
    sev = (severity or "").lower()
    cls = {
        "high": "severity-high",
        "medium": "severity-medium",
        "low": "severity-low",
    }.get(sev, "severity-medium")
    return f'<span class="{cls}">{severity}</span>'


def api_post(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    url = f"{BACKEND_URL.rstrip('/')}{path}"
    try:
        resp = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Cannot reach backend at {BACKEND_URL}. "
            "Is the FastAPI server running?"
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            f"Backend request timed out after {REQUEST_TIMEOUT}s."
        ) from exc

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:  # noqa: BLE001
            detail = resp.text
        raise RuntimeError(f"API {path} failed ({resp.status_code}): {detail}")
    return resp.json()


def api_get(path: str) -> Dict[str, Any]:
    url = f"{BACKEND_URL.rstrip('/')}{path}"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "detail": str(exc)}


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("⚒️ PromptSmith")
st.caption(
    "Context-aware prompt optimizer — cut LLM iteration cycles and API costs "
    "with local codebase context + NVIDIA NIM."
)

health = api_get("/health")
cols_h = st.columns([1, 1, 2])
with cols_h[0]:
    if health.get("status") == "ok":
        st.success("Backend online", icon="✅")
    else:
        st.error("Backend offline", icon="⚠️")
with cols_h[1]:
    st.metric("Indexed chunks", health.get("chunks_in_store", "—"))
with cols_h[2]:
    if not health.get("nvidia_key_set", False):
        st.warning("NVIDIA_API_KEY not set on backend — optimize/evaluate will fail.")

st.divider()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "result" not in st.session_state:
    st.session_state.result = None
if "evaluation" not in st.session_state:
    st.session_state.evaluation = None

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Input")
    prompt = st.text_area(
        "Paste your prompt here",
        height=300,
        placeholder=(
            "e.g. Write tests for the user stuff, make them good and cover "
            "the important cases..."
        ),
        key="prompt_input",
    )
    intent = st.text_input(
        "What are you trying to do?",
        placeholder="e.g., Generate unit tests for UserService.authenticate",
        key="intent_input",
    )
    repo_path = st.text_input(
        "Repo path",
        value="./demo_repo",
        key="repo_input",
    )
    test_input = st.text_input(
        "Test input for evaluation (optional)",
        placeholder="e.g., Generate 2 unit tests for authenticating a valid user",
        key="test_input",
    )

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        run_optimize = st.button(
            "Analyze & Optimize",
            type="primary",
            use_container_width=True,
        )
    with col_btn2:
        run_index = st.button(
            "Re-index Repo",
            use_container_width=True,
        )

    if run_index:
        with st.spinner("Indexing repository..."):
            try:
                idx = api_post("/index", {"repo_path": repo_path})
                st.success(
                    f"Indexed {idx.get('chunks_indexed', 0)} chunks "
                    f"from {idx.get('files_scanned', 0)} files."
                )
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

    if run_optimize:
        if not prompt.strip():
            st.error("Please paste a prompt first.")
        else:
            st.session_state.evaluation = None
            with st.spinner("Analyzing, retrieving code context, and optimizing via NVIDIA NIM..."):
                try:
                    # Ensure index exists
                    try:
                        api_post("/index", {"repo_path": repo_path})
                    except Exception:  # noqa: BLE001
                        pass

                    result = api_post(
                        "/optimize",
                        {
                            "prompt": prompt,
                            "intent": intent or prompt,
                            "repo_path": repo_path,
                        },
                    )
                    st.session_state.result = result

                    if test_input.strip():
                        with st.spinner("Running A/B evaluation (this may take a minute)..."):
                            evaluation = api_post(
                                "/evaluate",
                                {
                                    "original_prompt": result["original"],
                                    "optimized_prompt": result["optimized"],
                                    "test_input": test_input.strip(),
                                },
                            )
                            st.session_state.evaluation = evaluation
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                    st.session_state.result = None

with right:
    st.subheader("Results")
    result: Optional[Dict[str, Any]] = st.session_state.result

    if result is None:
        st.info(
            "Paste a vague prompt on the left and click **Analyze & Optimize**. "
            "Try: *\"Generate tests for user authentication\"* against `./demo_repo`."
        )
    else:
        st.markdown("#### Optimized Prompt")
        st.code(result.get("optimized", ""), language="markdown")

        orig_tok = result.get("original_tokens") or 0
        opt_tok = result.get("optimized_tokens") or 0
        if orig_tok > 0:
            reduction = round(((orig_tok - opt_tok) / orig_tok) * 100, 1)
        else:
            reduction = 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Original Tokens", orig_tok)
        m2.metric("Optimized Tokens", opt_tok)
        m3.metric("Reduction %", f"{reduction}%")

        if reduction > 0:
            st.success(f"Prompt is ~{reduction}% shorter by token count.")
        elif reduction < 0:
            st.warning(
                "Optimized prompt is longer — usually because structured "
                "schema + code context were injected (higher quality, fewer iterations)."
            )

        analysis = result.get("analysis") or {}
        issues: List[Dict[str, str]] = analysis.get("issues") or []
        score = analysis.get("score", "—")

        with st.expander(f"Issues Found (quality score: {score}/10)", expanded=True):
            if not issues:
                st.success("No anti-patterns detected.")
            else:
                for issue in issues:
                    sev = (issue.get("severity") or "Medium").lower()
                    label = f"**{issue.get('pattern', '')}** — {issue.get('message', '')}"
                    if sev == "high":
                        st.error(label)
                    elif sev == "medium":
                        st.warning(label)
                    else:
                        st.success(label)

        context_used = result.get("context_used") or []
        with st.expander("Code Context Injected", expanded=True):
            if not context_used:
                st.write("No code chunks were retrieved. Index the repo and refine intent.")
            else:
                for chunk in context_used:
                    if isinstance(chunk, dict):
                        name = chunk.get("name", "?")
                        file_path = chunk.get("file", "?")
                        ctype = chunk.get("type", "")
                        lines = f"{chunk.get('line_start', '?')}-{chunk.get('line_end', '?')}"
                        st.markdown(
                            f"- `{file_path}` · **{name}** ({ctype}) lines {lines}"
                        )
                    else:
                        st.markdown(f"- `{chunk}`")

        # -----------------------------------------------------------------
        # Evaluation panel
        # -----------------------------------------------------------------
        evaluation = st.session_state.evaluation
        if evaluation:
            st.markdown("---")
            st.markdown("#### A/B Evaluation")
            orig = evaluation.get("original") or {}
            opt = evaluation.get("optimized") or {}
            savings = evaluation.get("savings") or {}
            judgment = evaluation.get("judgment") or {}

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Original**")
                st.metric("Total tokens", orig.get("total_tokens", "—"))
                st.metric("Cost (est. USD)", f"${orig.get('cost_usd', 0):.6f}")
                st.metric("Latency (ms)", orig.get("latency_ms", "—"))
                with st.expander("Original output"):
                    st.write(orig.get("output", ""))

            with c2:
                st.markdown("**Optimized**")
                st.metric("Total tokens", opt.get("total_tokens", "—"))
                st.metric("Cost (est. USD)", f"${opt.get('cost_usd', 0):.6f}")
                st.metric("Latency (ms)", opt.get("latency_ms", "—"))
                with st.expander("Optimized output"):
                    st.write(opt.get("output", ""))

            winner = judgment.get("winner", "optimized")
            score_j = judgment.get("score", "—")
            reasoning = judgment.get("reasoning", "")

            if winner == "optimized":
                st.success(
                    f"Winner: **optimized** · Quality score: **{score_j}/10**\n\n"
                    f"{reasoning}"
                )
            else:
                st.warning(
                    f"Winner: **{winner}** · Quality score: **{score_j}/10**\n\n"
                    f"{reasoning}"
                )

            cost_pct = savings.get("cost_savings_pct", 0)
            st.markdown(
                f"**Estimated cost savings per call: {cost_pct}%** "
                f"(token savings: {savings.get('token_savings_pct', 0)}%)"
            )

st.divider()
st.caption(
    "PromptSmith · Embeddings: sentence-transformers/all-MiniLM-L6-v2 (local) · "
    "Vector store: ChromaDB · LLM: NVIDIA NIM free tier"
)
