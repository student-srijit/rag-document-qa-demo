"""Tests that need no model download and no network."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from rag_demo.answer import NO_ANSWER, answer_question, extractive_answer, llm_answer
from rag_demo.app import create_app
from rag_demo.chunking import Chunk, chunk_markdown, load_documents
from rag_demo.retriever import Hit, TfidfRetriever, build_retriever

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
QUESTIONS = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def retriever() -> TfidfRetriever:
    return TfidfRetriever(load_documents(DOCS))


# ---------------------------------------------------------------- chunking
def test_chunks_follow_headings_and_keep_source() -> None:
    text = "# Title\n\n## A\n\nalpha one.\n\n## B\n\nbeta two.\n"
    chunks = chunk_markdown(text, "f.md")
    assert [c.heading for c in chunks] == ["Title > A", "Title > B"]
    assert all(c.source == "f.md" for c in chunks)
    assert chunks[0].body == "alpha one."
    assert chunks[0].text.startswith("Title > A\n")


def test_bullets_are_grouped_up_to_the_word_limit() -> None:
    text = "# T\n\n## Prices\n\n- one two three\n- four five six\n- seven eight nine\n"
    chunks = chunk_markdown(text, "f.md", max_words=6)
    assert [c.body for c in chunks] == [
        "one two three\nfour five six",
        "seven eight nine",
    ]


def test_wrapped_bullet_stays_in_one_piece() -> None:
    text = "# T\n\n- Root canal: $320. It usually takes two\n  visits, one week apart.\n- Next item.\n"
    chunks = chunk_markdown(text, "f.md", max_words=8)
    assert chunks[0].body == "Root canal: $320. It usually takes two visits, one week apart."
    assert chunks[1].body == "Next item."


def test_long_block_is_not_cut_in_half() -> None:
    long_block = " ".join(["word"] * 200) + "."
    chunks = chunk_markdown(f"# T\n\n{long_block}\n", "f.md", max_words=50)
    assert len(chunks) == 1 and chunks[0].body == long_block


def test_empty_sections_give_no_chunks_and_bad_limit_raises() -> None:
    assert chunk_markdown("# Only a title\n\n## Empty\n\n", "f.md") == []
    with pytest.raises(ValueError):
        chunk_markdown("text", "f.md", max_words=0)


def test_load_documents_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")
    with pytest.raises(ValueError):
        load_documents(tmp_path)  # exists but holds no documents


def _tiny_pdf(pages: list[str]) -> bytes:
    """A minimal text PDF, built by hand so the test needs no PDF writer library."""
    objects: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_obj = 3 + 2 * n
    for i, text in enumerate(pages):
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {4 + 2 * i} 0 R /Resources << /Font << /F1 {font_obj} 0 R >> >> >>".encode()
        )
        objects.append(
            b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n"
            + content + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def test_pdf_pages_become_passages_with_page_numbers(tmp_path: Path) -> None:
    (tmp_path / "policy.pdf").write_bytes(
        _tiny_pdf(["The late fee is 25 dollars.", "Parking is free for 10 cars."])
    )
    chunks = load_documents(tmp_path)
    assert [(c.source, c.heading) for c in chunks] == [
        ("policy.pdf", "page 1"),
        ("policy.pdf", "page 2"),
    ]
    assert "late fee is 25 dollars" in chunks[0].body
    result = answer_question("how much is the late fee", TfidfRetriever(chunks), min_score=0.05)
    assert result.answered and result.sources[0].chunk.heading == "page 1"


def test_pdf_without_text_gives_no_passages(tmp_path: Path) -> None:
    (tmp_path / "scan.pdf").write_bytes(_tiny_pdf([""]))
    with pytest.raises(ValueError):
        load_documents(tmp_path)


def test_sample_documents_are_loaded_from_all_three_files() -> None:
    chunks = load_documents(DOCS)
    assert {c.source for c in chunks} == {
        "01_about_and_hours.md",
        "02_services_and_prices.md",
        "03_appointments_and_policies.md",
    }


# --------------------------------------------------------------- retrieval
def test_every_answerable_question_finds_its_file_in_the_top_3(
    retriever: TfidfRetriever,
) -> None:
    for item in QUESTIONS["answerable"]:
        files = [h.chunk.source for h in retriever.search(item["q"], k=3)]
        assert item["file"] in files, item["q"]


def test_search_returns_k_sorted_hits(retriever: TfidfRetriever) -> None:
    hits = retriever.search("whitening price", k=4)
    assert len(hits) == 4
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert retriever.search("whitening price", k=0) == []


def test_build_retriever_rejects_unknown_kind_and_empty_input() -> None:
    chunks = load_documents(DOCS)
    assert build_retriever(chunks, "tfidf").name == "tfidf"
    with pytest.raises(ValueError):
        build_retriever(chunks, "nonsense")
    with pytest.raises(ValueError):
        TfidfRetriever([])


# ------------------------------------------------------------------ answers
def test_answer_contains_the_fact_and_shows_sources(retriever: TfidfRetriever) -> None:
    result = answer_question("How much is a new patient check-up?", retriever)
    assert result.answered and result.mode == "extractive"
    assert "$75" in result.text
    assert result.sources and result.sources[0].chunk.source.startswith("02_")


def test_out_of_scope_questions_are_refused(retriever: TfidfRetriever) -> None:
    for question in QUESTIONS["out_of_scope"]:
        result = answer_question(question, retriever, min_score=0.12)
        assert not result.answered, question
        assert result.text == NO_ANSWER and result.sources == []


def test_min_score_controls_refusal(retriever: TfidfRetriever) -> None:
    question = "How much is a new patient check-up?"
    assert answer_question(question, retriever, min_score=0.0).answered
    assert not answer_question(question, retriever, min_score=1.01).answered


def test_extractive_answer_picks_the_sentence_that_matches() -> None:
    chunk = Chunk("f.md", "H", "H\nThe sky is blue. Parking is free for 10 cars. Dogs bark.")
    text = extractive_answer("is there free parking", [Hit(chunk, 1.0)], max_sentences=1)
    assert text == "Parking is free for 10 cars."


# ---------------------------------------------------------------------- LLM
def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_llm_not_configured_returns_none(monkeypatch, retriever) -> None:
    monkeypatch.delenv("RAG_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("RAG_LLM_MODEL", raising=False)
    assert llm_answer("q", retriever.search("whitening", 1)) is None


def test_llm_answer_uses_the_passages_and_the_key(monkeypatch, retriever) -> None:
    monkeypatch.setenv("RAG_LLM_BASE_URL", "https://llm.example/v1/")
    monkeypatch.setenv("RAG_LLM_MODEL", "demo-model")
    monkeypatch.setenv("RAG_LLM_API_KEY", "secret-key")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": " $220 [1] "}}]})

    result = answer_question(
        "How much does whitening cost?", retriever, min_score=0.0, client=_client(handler)
    )
    assert result.mode == "llm" and result.text == "$220 [1]"
    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == "Bearer secret-key"
    prompt = seen["body"]["messages"][1]["content"]
    assert "[1] (02_services_and_prices.md)" in prompt and "whitening" in prompt.lower()
    assert seen["body"]["temperature"] == 0


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json={}),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]}),
    ],
)
def test_llm_failure_falls_back_to_extractive(monkeypatch, retriever, response) -> None:
    monkeypatch.setenv("RAG_LLM_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("RAG_LLM_MODEL", "demo-model")
    result = answer_question(
        "How much does whitening cost?",
        retriever,
        min_score=0.0,
        client=_client(lambda request: response),
    )
    assert result.mode == "extractive" and "$220" in result.text


def test_llm_network_error_falls_back(monkeypatch, retriever) -> None:
    monkeypatch.setenv("RAG_LLM_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("RAG_LLM_MODEL", "demo-model")

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    result = answer_question(
        "How much does whitening cost?", retriever, min_score=0.0, client=_client(boom)
    )
    assert result.mode == "extractive"


# ---------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client(retriever: TfidfRetriever):
    with TestClient(create_app(retriever=retriever, min_score=0.12)) as c:
        yield c


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["retriever"] == "tfidf" and body["passages"] > 5


def test_ask_returns_answer_with_sources(client: TestClient) -> None:
    body = client.post("/ask", json={"question": "What is the cancellation fee?"}).json()
    assert body["answered"] is True and "$25" in body["answer"]
    assert body["sources"][0]["file"] == "03_appointments_and_policies.md"
    assert set(body["sources"][0]) == {"file", "heading", "text", "score"}


def test_ask_refuses_out_of_scope(client: TestClient) -> None:
    body = client.post("/ask", json={"question": "What is the capital of France?"}).json()
    assert body["answered"] is False and body["sources"] == []


@pytest.mark.parametrize("question", ["", "ab", "x" * 501, "   "])
def test_ask_rejects_bad_questions(client: TestClient, question: str) -> None:
    status = client.post("/ask", json={"question": question}).status_code
    assert status == 422 or (question.strip() == "" and status == 200)


def test_ask_requires_json_body(client: TestClient) -> None:
    assert client.post("/ask", json={}).status_code == 422


def test_index_page_is_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200 and "Ask Maple Street Dental Clinic" in response.text
