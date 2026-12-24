"""Grounded tools for the Researcher and Critic agents.

Uses local documents inside knowledge_base/ with semantic search powered by
Ollama's `nomic-embed-text` embeddings (falling back cleanly to keyword overlap
if Ollama embeddings are unavailable).
"""

import json
import math
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_core.tools import tool

KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"

# Simple in-memory cache so we don't re-embed unchanged chunks across calls
_EMBED_CACHE: Dict[str, List[float]] = {}


def _list_kb_files() -> List[Path]:
    if not KB_DIR.exists():
        return []
    return sorted(
        p for p in KB_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )


def _chunk_text(text: str, filename: str) -> List[Tuple[str, str]]:
    """Split a markdown/text document into section-level chunks."""
    sections = re.split(r"\n(?=#{1,3}\s)", text.strip())
    chunks: List[Tuple[str, str]] = []
    for section in sections:
        cleaned = section.strip()
        if len(cleaned) >= 40:
            chunks.append((filename, cleaned))
    return chunks or [(filename, text.strip())]


def _get_embedding(text: str) -> List[float] | None:
    if text in _EMBED_CACHE:
        return _EMBED_CACHE[text]
    try:
        payload = json.dumps({"model": EMBED_MODEL, "prompt": text}).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_EMBED_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vec = data.get("embedding")
        if isinstance(vec, list) and vec:
            _EMBED_CACHE[text] = vec
            return vec
    except Exception:
        return None
    return None


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _keyword_score(query: str, text: str) -> float:
    stop = {"the", "and", "for", "with", "that", "this", "from", "into", "about", "what", "how"}
    q_terms = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2 and t not in stop}
    if not q_terms:
        return 0.0
    t_terms = re.findall(r"[a-z0-9]+", text.lower())
    if not t_terms:
        return 0.0
    hits = sum(1 for t in t_terms if t in q_terms)
    unique_hits = len(q_terms.intersection(t_terms))
    return unique_hits * 2.0 + hits / max(len(t_terms), 1)


def get_available_filenames() -> List[str]:
    return [p.name for p in _list_kb_files()]


def search_kb_chunks(query: str, top_k: int = 3) -> Tuple[str, List[Tuple[str, float, str]]]:
    """Return (method_used, [(filename, score, chunk_text), ...])."""
    chunks: List[Tuple[str, str]] = []
    for path in _list_kb_files():
        text = path.read_text(encoding="utf-8")
        chunks.extend(_chunk_text(text, path.name))

    if not chunks:
        return "none", []

    query_vec = _get_embedding(query)
    if query_vec is not None:
        scored: List[Tuple[str, float, str]] = []
        all_embedded = True
        for fname, chunk in chunks:
            cvec = _get_embedding(chunk)
            if cvec is None:
                all_embedded = False
                break
            scored.append((fname, _cosine_similarity(query_vec, cvec), chunk))
        if all_embedded:
            scored.sort(key=lambda item: item[1], reverse=True)
            return f"semantic ({EMBED_MODEL})", scored[:top_k]

    # Fallback: keyword overlap scoring
    scored_kw = [(fname, _keyword_score(query, chunk), chunk) for fname, chunk in chunks]
    scored_kw.sort(key=lambda item: item[1], reverse=True)
    return "keyword", scored_kw[:top_k]


@tool
def list_documents() -> str:
    """List all documents available in the local knowledge base."""
    files = _list_kb_files()
    if not files:
        return "No documents found in knowledge_base/."
    lines = []
    for p in files:
        first_line = p.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        lines.append(f"- {p.name}: {first_line} ({p.stat().st_size} bytes)")
    return "Available knowledge base documents:\n" + "\n".join(lines)


@tool
def search_documents(query: str, top_k: int = 3) -> str:
    """Search the local knowledge base for sections relevant to a query."""
    method, results = search_kb_chunks(query, top_k=top_k)
    if not results:
        return "No relevant documents found."
    formatted = [f"Search method: {method}"]
    for idx, (fname, score, chunk) in enumerate(results, start=1):
        snippet = chunk if len(chunk) <= 1200 else chunk[:1200] + "..."
        formatted.append(f"\n[{idx}] Source: {fname} (score={score:.3f})\n{snippet}")
    return "\n".join(formatted)


@tool
def read_document(filename: str) -> str:
    """Read the full contents of a specific document from knowledge_base/ by filename."""
    safe_name = Path(filename).name
    target = KB_DIR / safe_name
    if not target.exists() or not target.is_file():
        available = ", ".join(get_available_filenames())
        return f"Error: Document '{safe_name}' not found. Available: {available}"
    return f"=== {safe_name} ===\n" + target.read_text(encoding="utf-8")


def audit_draft_metrics(draft: str, available_sources: List[str]) -> Dict[str, object]:
    """Deterministic structural and citation checks used by the Critic node."""
    words = re.findall(r"\b\w+\b", draft)
    word_count = len(words)
    headings = re.findall(r"^#{1,3}\s+.+", draft, flags=re.MULTILINE)
    cited_sources = sorted(
        {src for src in available_sources if src in draft}
    )

    issues: List[str] = []
    if word_count < 160:
        issues.append(f"Draft is too short ({word_count} words; target at least 160 words).")
    elif word_count > 650:
        issues.append(f"Draft is too long ({word_count} words; keep it concise under 650 words).")
    if len(headings) < 3:
        issues.append(f"Draft has only {len(headings)} markdown heading(s); include at least 3 sections.")
    if len(cited_sources) < 2:
        issues.append(
            f"Draft cites only {len(cited_sources)} valid source filename(s) ({cited_sources}); "
            "cite at least 2 sources inline using exact filenames like [02_agent_architectures.md]."
        )

    return {
        "word_count": word_count,
        "heading_count": len(headings),
        "cited_sources": cited_sources,
        "issues": issues,
        "passed": len(issues) == 0,
    }


RESEARCH_TOOLS = [list_documents, search_documents, read_document]
