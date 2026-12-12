"""Answer a question from retrieved passages, with sources, or say "I don't know"."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import httpx

from rag_demo.retriever import Hit, Retriever

NO_ANSWER = (
    "I could not find this in the documents I have. Please contact the clinic "
    "reception for help."
)

_STOP = set(
    "a an the is are was were do does did can could i you we it of to in on at for "
    "and or my your our how what when where who which why much many".split()
)


@dataclass
class Answer:
    text: str
    answered: bool
    mode: str  # "extractive", "llm" or "no_answer"
    sources: list[Hit] = field(default_factory=list)


_WORD = re.compile(r"\$?[a-z0-9]+(?:[:.\-,'][a-z0-9]+)*")


def _stem(word: str) -> str:
    """Crude plural handling: 'cancellations' and 'cancellation' match."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _tokens(text: str) -> set[str]:
    """Words of `text` without stop words and trailing punctuation.

    Inner punctuation stays, so '9:00', '555-0199' and '$25' remain whole words.
    """
    return {_stem(t) for t in _WORD.findall(text.lower()) if t not in _STOP}


def _sentences(body: str) -> list[str]:
    parts: list[str] = []
    for line in body.splitlines():
        parts.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip())
    return parts


def extractive_answer(question: str, hits: list[Hit], max_sentences: int = 2) -> str:
    """The sentences of the best passage that share the most words with the question."""
    query = _tokens(question)
    sentences = _sentences(hits[0].chunk.body)
    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (-len(query & _tokens(item[1])), item[0]),
    )
    keep = sorted(i for i, _ in ranked[:max_sentences])
    return "\n".join(sentences[i] for i in keep)


def _llm_settings() -> tuple[str, str, str] | None:
    base = os.environ.get("RAG_LLM_BASE_URL")
    model = os.environ.get("RAG_LLM_MODEL")
    if not base or not model:
        return None
    return base.rstrip("/"), model, os.environ.get("RAG_LLM_API_KEY", "")


def llm_answer(
    question: str, hits: list[Hit], client: httpx.Client | None = None
) -> str | None:
    """Ask an OpenAI-compatible chat API to answer only from the passages.

    Needs RAG_LLM_BASE_URL and RAG_LLM_MODEL (and RAG_LLM_API_KEY if the provider
    needs one). Returns None when not configured or when the call fails, so the
    caller can fall back to the extractive answer.
    """
    settings = _llm_settings()
    if settings is None:
        return None
    base, model, key = settings
    passages = "\n\n".join(
        f"[{i}] ({h.chunk.source}) {h.chunk.text}" for i, h in enumerate(hits, 1)
    )
    system = (
        "You answer questions for a business using ONLY the numbered passages. "
        "If the passages do not contain the answer, reply exactly: "
        f"{NO_ANSWER} Keep answers short and cite passage numbers like [1]."
    )
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"Passages:\n{passages}\n\nQuestion: {question}",
            },
        ],
    }
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    own = client is None
    client = client or httpx.Client(timeout=30)
    try:
        response = client.post(
            f"{base}/chat/completions", json=payload, headers=headers
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip() or None
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        return None
    finally:
        if own:
            client.close()


def answer_question(
    question: str,
    retriever: Retriever,
    k: int = 3,
    min_score: float = 0.2,
    client: httpx.Client | None = None,
) -> Answer:
    """Answer `question` from the documents, or refuse if nothing matches well.

    Args:
        question: The user's question.
        retriever: Finds the passages.
        k: Number of passages to retrieve and show as sources.
        min_score: Below this best score the bot refuses instead of guessing.
            It depends on the retriever (cosine scores differ between TF-IDF and
            embeddings), so tune it on your own questions, see eval/run_eval.py.
        client: Optional HTTP client for the LLM call (used in tests).
    """
    hits = retriever.search(question, k=k)
    if not hits or hits[0].score < min_score:
        return Answer(NO_ANSWER, answered=False, mode="no_answer", sources=[])
    generated = llm_answer(question, hits, client=client)
    if generated is not None:
        return Answer(generated, answered=True, mode="llm", sources=hits)
    return Answer(
        extractive_answer(question, hits),
        answered=True,
        mode="extractive",
        sources=hits,
    )
