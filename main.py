"""
Main Orchestration Pipeline for Autonomous Code Analysis Agent.

LangGraph + Gemini + Hybrid-RAG `search_codebase` tool + Async SQLite
checkpointing. Used by the Streamlit UI (run_agent_query) and an interactive CLI.

What makes this version faster / more reliable:
  * Model failover: if the primary Gemini model returns 503/429/timeout, short
    jittered retries run first, then the next model in config.MODEL_CHAIN is
    used. A model that keeps failing is skipped for MODEL_COOLDOWN seconds.
  * Fast path: small snippets are sent in the prompt directly -> ONE model
    call, no embeddings, no reranker, no tool round trips.
  * Big inputs: the search index is cached per content hash, and the CPU-heavy
    embedding / reranking work runs in a worker thread so it never freezes
    the event loop.
  * Each review gets its own thread id by default, so old reviews are not
    re-sent to the model on every click (history grew without bound before).
  * `warm_up()` preloads the ML models once at startup.
"""

import asyncio
import hashlib
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Optional
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# phase*.py scripts live under src/, this file at the project root.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config import (  # noqa: E402
    DB_PATH,
    MODEL_CHAIN,
    MODEL_COOLDOWN,
    RECURSION_LIMIT,
    REQUEST_TIMEOUT,
    RETRY_DELAYS,
    SMALL_CODE_CHARS,
    backoff_delay,
    is_transient,
)
from phase3_hybrid_rag import (  # noqa: E402
    EMBEDDING_MODEL,
    HybridIndex,
    Reranker,
    chunk_source,
    hybrid_search,
)

SYSTEM_PROMPT_WITH_TOOLS = (
    "You are a strict Senior Software Engineer. You have a `search_codebase` "
    "tool that searches the code provided for this task (the snippet under "
    "review, plus any attached context files). "
    "MANDATORY: before judging or calling any function, class or method that "
    "the snippet imports or uses but does not define, call `search_codebase` "
    "to look up its real definition and signature. Never guess parameter or "
    "return types. If the search finds nothing for a name, say explicitly in "
    "your review that you could not verify it, and do not invent its signature. "
    "Structure your response exactly as instructed in the user's message."
)

SYSTEM_PROMPT_NO_TOOLS = (
    "You are a strict Senior Software Engineer. All the code you need is in "
    "the message. Structure your response exactly as instructed in the "
    "user's message."
)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# --- Heavy model caching (loaded once per process) ---------------------------
_EMBEDDER = None
_RERANKER: Optional[Reranker] = None
_MODEL_LOCK = threading.Lock()


def _get_embedder():
    global _EMBEDDER
    with _MODEL_LOCK:
        if _EMBEDDER is None:
            from sentence_transformers import SentenceTransformer
            _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL)
        return _EMBEDDER


def _get_reranker() -> Reranker:
    global _RERANKER
    with _MODEL_LOCK:
        if _RERANKER is None:
            _RERANKER = Reranker()
        return _RERANKER


def warm_up() -> None:
    """Preload embedding + reranker weights. Call once at app start (e.g.
    inside a Streamlit @st.cache_resource function) so the first user click
    isn't the one paying the multi-second load."""
    _get_embedder()
    _get_reranker()


# --- Index cache --------------------------------------------------------------
_INDEX_CACHE: "OrderedDict[str, HybridIndex]" = OrderedDict()
_INDEX_CACHE_MAX = 8
_INDEX_LOCK = threading.Lock()


def _get_index(context_files: dict[str, str]) -> Optional[HybridIndex]:
    """Build (or reuse) the hybrid index for exactly this code. Re-running a
    review on the same code skips chunking + embedding entirely."""
    digest = hashlib.sha1()
    for name in sorted(context_files):
        digest.update(f"{name}\0{context_files[name]}\0".encode("utf-8", "ignore"))
    key = digest.hexdigest()

    with _INDEX_LOCK:
        if key in _INDEX_CACHE:
            _INDEX_CACHE.move_to_end(key)
            return _INDEX_CACHE[key]

    chunks: list[dict] = []
    for filename, source in context_files.items():
        chunks.extend(chunk_source(filename, source))
    if not chunks:
        return None

    index = HybridIndex(embedder=_get_embedder())
    index.build(chunks)

    with _INDEX_LOCK:
        _INDEX_CACHE[key] = index
        while len(_INDEX_CACHE) > _INDEX_CACHE_MAX:
            _INDEX_CACHE.popitem(last=False)
    return index


def build_codebase_tool(index: HybridIndex):
    """`search_codebase` tool bound to an already-built index."""
    reranker = _get_reranker()

    @tool
    async def search_codebase(query: str) -> str:
        """Search the code provided for this task (the snippet under review
        and any attached context files) for functions or classes relevant
        to the query. Use this to find how a function is used elsewhere, or
        to check a helper before judging it."""
        # Embedding + cross-encoder are CPU-bound: keep them off the event loop.
        results = await asyncio.to_thread(hybrid_search, index, reranker, query, 8, 3)
        if not results:
            return "No relevant code found for that query."
        return "\n".join(
            f"--- {c['type']} {c['name']} ({c['file']}:{c['start_line']}) ---\n{c['text']}\n"
            for c, _ in results
        )

    return search_codebase


# --- LLM calls with retry + failover -----------------------------------------
_LLMS: dict[str, ChatGoogleGenerativeAI] = {}
_COOLDOWN_UNTIL: dict[str, float] = {}


def _get_llm(model_name: str, api_key: str) -> ChatGoogleGenerativeAI:
    if model_name not in _LLMS:
        _LLMS[model_name] = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.2,
            google_api_key=api_key,
            # Keep the client's own retries small: we do bounded retries +
            # failover ourselves, so nested retries don't stretch the wait.
            max_retries=1,
            timeout=REQUEST_TIMEOUT,
        )
    return _LLMS[model_name]


def _models_to_try() -> list[str]:
    now = time.monotonic()
    healthy = [m for m in MODEL_CHAIN if _COOLDOWN_UNTIL.get(m, 0.0) <= now]
    return healthy or list(MODEL_CHAIN)  # all cooling down -> try everything


async def _invoke_with_failover(messages: list[BaseMessage], tools: list, api_key: str):
    last_error: Optional[BaseException] = None
    for model_name in _models_to_try():
        llm = _get_llm(model_name, api_key)
        runnable = llm.bind_tools(tools) if tools else llm
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                return await runnable.ainvoke(messages)
            except Exception as error:
                if not is_transient(error):
                    raise  # real bug (bad key, bad request...): don't mask it
                last_error = error
                if attempt < len(RETRY_DELAYS):
                    await asyncio.sleep(backoff_delay(RETRY_DELAYS[attempt]))
        _COOLDOWN_UNTIL[model_name] = time.monotonic() + MODEL_COOLDOWN
    assert last_error is not None
    raise last_error


# --- Helpers ------------------------------------------------------------------

def _extract_text(raw_content) -> str:
    if isinstance(raw_content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in raw_content
        )
    if isinstance(raw_content, dict):
        return raw_content.get("text", str(raw_content))
    return str(raw_content)


def _compose_user_message(user_query: str, context_files: dict[str, str]) -> str:
    """Fast path only: make sure every attached file is actually in the
    prompt (skip ones the user already pasted into the query)."""
    extras = [
        f"### Attached file: {name}\n```python\n{source}\n```"
        for name, source in context_files.items()
        if source.strip() not in user_query
    ]
    return user_query + ("\n\n" + "\n\n".join(extras) if extras else "")


# --- Main entry point ---------------------------------------------------------

async def run_agent_query(
    user_query: str,
    session_id: Optional[str] = None,
    context_files: Optional[dict[str, str]] = None,
) -> tuple[str, list[dict]]:
    """
    Run one query through the agent. Returns (answer_text, tool_calls_made).

    session_id=None (default) -> a fresh thread per call: independent
    reviews, nothing from earlier clicks is re-sent to the model.
    Pass a fixed session_id (the CLI does) for a continuing conversation.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

    files = {k: v for k, v in (context_files or {}).items() if v and v.strip()}
    total_chars = sum(len(v) for v in files.values())

    tools: list = []
    if total_chars > SMALL_CODE_CHARS:
        index = await asyncio.to_thread(_get_index, files)
        if index is not None:
            tools = [build_codebase_tool(index)]

    system_prompt = SYSTEM_PROMPT_WITH_TOOLS if tools else SYSTEM_PROMPT_NO_TOOLS
    human_text = user_query if tools else _compose_user_message(user_query, files)
    session_id = session_id or f"review-{uuid.uuid4().hex}"

    async def call_model(state: AgentState):
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = await _invoke_with_failover(messages, tools, api_key)
        return {"messages": [response]}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_edge(START, "agent")
    if tools:
        workflow.add_node("tools", ToolNode(tools=tools))
        workflow.add_conditional_edges("agent", tools_condition)
        workflow.add_edge("tools", "agent")
    else:
        workflow.add_edge("agent", END)

    async with AsyncSqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        app = workflow.compile(checkpointer=checkpointer)
        config = {
            "configurable": {"thread_id": session_id},
            "recursion_limit": RECURSION_LIMIT,
        }
        response = await app.ainvoke(
            {"messages": [HumanMessage(content=human_text)]},
            config=config,
        )

    messages = response["messages"]

    # Only report tool calls from THIS turn (the thread history can contain
    # earlier turns when a fixed session_id is used).
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    tool_calls_made = [
        {"name": call["name"], "args": call.get("args", {})}
        for m in messages[last_human + 1:]
        for call in (getattr(m, "tool_calls", None) or [])
    ]

    return _extract_text(messages[-1].content), tool_calls_made


async def run_cli():
    print("Autonomous Code Analysis Agent")
    print("=" * 65)
    print("Type your query or 'exit' to quit. Paste code directly in your message.\n")

    session_id = "cli_session"  # fixed id -> the CLI keeps conversation memory

    while True:
        try:
            user_input = input(">>> ")
            if user_input.strip().lower() == "exit":
                print("Terminating agent pipeline. State preserved in SQLite.")
                break
            if not user_input.strip():
                continue

            output, tool_calls = await run_agent_query(user_input, session_id=session_id)
            if tool_calls:
                print("\n[Tool calls made]")
                for call in tool_calls:
                    print(f"  - {call['name']}({call['args']})")
            print(f"\n--- Senior Engineer Review ---\n{output}\n------------------------------\n")
        except Exception as error:
            print(f"Execution Error: {error}")


if __name__ == "__main__":
    asyncio.run(run_cli())