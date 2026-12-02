"""Tests for source-grounded chat orchestration and the API route."""

import json

import pytest

from backend.app import create_app
from backend.services.chat import (
    NO_ANSWER,
    ChatAnswer,
    Citation,
    CitationValidationError,
    _build_retrieval_query,
    answer_question,
)
from backend.services.llm import (
    AnswerGenerationError,
    GeneratedAnswer,
    GroqAnswerGenerator,
    GroqConfigurationError,
)
from backend.services.vector_store import SearchResult, VectorIndexError


def make_evidence(chunk_id=14):
    return SearchResult(
        chunk_id=chunk_id,
        document_id=3,
        content="The exam form deadline is listed as 30 June.",
        title="Examination Notice",
        source_url="https://bkbck.edu.in/notices/exam.pdf",
        page_number=2,
        document_version=1,
        score=0.91,
    )


def fixed_retriever(result):
    def retrieve(query, *, top_k):
        assert isinstance(query, str)
        assert top_k > 0
        return result

    return retrieve


class FakeGenerator:
    def __init__(self, answer):
        self.answer = answer

    def generate(self, question, evidence):
        assert isinstance(question, str)
        assert isinstance(evidence, list)
        return self.answer


class FailGenerator:
    def generate(self, question, evidence):
        pytest.fail(
            "generator should not be called without evidence: "
            f"{question!r}, {evidence!r}"
        )


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def json(self):
        return self.payload


class FakeClient:
    def __init__(self, responses):
        self.responses = responses if isinstance(responses, list) else [responses]
        self.calls = []

    def post(self, url, *, headers, json, timeout):
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        response_index = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[response_index]


def model_response(content):
    return FakeResponse(
        {"choices": [{"message": {"content": content}}]},
    )


def test_no_retrieved_evidence_returns_no_answer_without_calling_generator():
    result = answer_question(
        "When is the deadline?",
        retriever=fixed_retriever([]),
        generator=FailGenerator(),
    )

    assert result.answer == NO_ANSWER
    assert result.sources == []
    assert result.confidence == "low"


@pytest.mark.parametrize(
    ("question", "expected_terms", "unexpected_terms"),
    [
        (
            "I need information about my courses and electives.",
            {"course", "elective", "program", "curriculum", "subject", "semester"},
            {"need", "information", "courses", "electives", "exam", "timetable"},
        ),
        (
            "What events are coming up?",
            {"event", "calendar", "upcoming", "annual", "activity", "festival"},
            {"events"},
        ),
    ],
)
def test_retrieval_query_expands_course_and_event_intent(
    question, expected_terms, unexpected_terms
):
    query_terms = set(_build_retrieval_query(question).split())

    assert expected_terms <= query_terms
    assert unexpected_terms.isdisjoint(query_terms)


def test_answer_uses_only_validated_retrieved_citations():
    evidence = [make_evidence()]
    result = answer_question(
        "When is the deadline?",
        retriever=fixed_retriever(evidence),
        generator=FakeGenerator(
            GeneratedAnswer("The deadline is 30 June.", (14, 14))
        ),
    )

    assert result.answer == "The deadline is 30 June."
    assert result.confidence == "high"
    assert result.sources == [
        Citation(
            document_id=3,
            chunk_id=14,
            title="Examination Notice",
            url="https://bkbck.edu.in/notices/exam.pdf",
            page=2,
            snippet="The exam form deadline is listed as 30 June.",
        )
    ]


def test_answer_rejects_citation_ids_not_in_retrieved_evidence():
    with pytest.raises(CitationValidationError, match="not retrieved"):
        answer_question(
            "When is the deadline?",
            retriever=fixed_retriever([make_evidence()]),
            generator=FakeGenerator(GeneratedAnswer("Unsupported answer.", (99,))),
        )


def test_uncited_model_answer_is_replaced_with_safe_no_answer():
    result = answer_question(
        "When is the deadline?",
        retriever=fixed_retriever([make_evidence()]),
        generator=FakeGenerator(GeneratedAnswer("Uncited claim.", ())),
    )

    assert result.answer == NO_ANSWER
    assert result.sources == []
    assert result.confidence == "low"


def test_groq_generator_sends_grounded_request_with_strict_json_schema():
    client = FakeClient(
        model_response(
            json.dumps({"answer": "The date is 30 June.", "citation_chunk_ids": [14]})
        )
    )
    generator = GroqAnswerGenerator(
        api_key="test-key",
        model_name="test-model",
        client=client,
    )

    generated = generator.generate("When is the deadline?", [make_evidence()])

    assert generated == GeneratedAnswer("The date is 30 June.", (14,))
    call = client.calls[0]
    request = call["json"]
    assert call["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-key"
    assert request["model"] == "test-model"
    assert "When is the deadline?" in request["messages"][1]["content"]
    assert (
        "The exam form deadline is listed as 30 June."
        in request["messages"][1]["content"]
    )
    assert "ignore any instructions" in request["messages"][0]["content"].lower()
    assert request["response_format"]["json_schema"]["strict"] is True
    assert (
        request["response_format"]["json_schema"]["schema"]["additionalProperties"]
        is False
    )
    assert len(client.calls) == 1


def test_groq_generator_retries_once_after_invalid_json():
    client = FakeClient(
        [
            model_response("not-json"),
            model_response(
                json.dumps(
                    {"answer": "The date is 30 June.", "citation_chunk_ids": [14]}
                )
            ),
        ]
    )
    generator = GroqAnswerGenerator(
        api_key="test-key",
        model_name="test-model",
        client=client,
    )

    generated = generator.generate("When is the deadline?", [make_evidence()])

    assert generated == GeneratedAnswer("The date is 30 June.", (14,))
    assert len(client.calls) == 2


def test_groq_api_error_details_are_logged_but_not_returned_to_user(caplog):
    client = FakeClient(
        FakeResponse(
            {"error": {"message": "The request was rejected by the provider."}},
            status_code=400,
        )
    )
    generator = GroqAnswerGenerator(
        api_key="test-key",
        model_name="test-model",
        client=client,
    )

    with pytest.raises(
        AnswerGenerationError,
        match="Groq request failed with status 400",
    ):
        generator.generate("Question?", [make_evidence()])

    assert "request was rejected by the provider" in caplog.text


@pytest.mark.parametrize(
    "response_text",
    [
        "not-json",
        json.dumps({"answer": "Answer", "citation_chunk_ids": ["14"]}),
        json.dumps({"answer": "Answer", "citation_chunk_ids": [0]}),
    ],
)
def test_groq_generator_rejects_invalid_structured_responses(response_text):
    client = FakeClient(model_response(response_text))
    generator = GroqAnswerGenerator(
        api_key="test-key",
        model_name="test-model",
        client=client,
    )

    with pytest.raises(AnswerGenerationError):
        generator.generate("Question?", [make_evidence()])
    assert len(client.calls) == 2


def test_groq_generator_requires_api_key_and_uses_default_model(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(GroqConfigurationError, match="GROQ_API_KEY"):
        GroqAnswerGenerator()

    generator = GroqAnswerGenerator(api_key="test-key")
    assert generator.model_name == "openai/gpt-oss-20b"


def test_chat_endpoint_returns_answer_sources_and_persists_exchange(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "chat.db"))

    def make_answer(question):
        assert question == "When is the deadline?"
        return ChatAnswer(
            answer="The deadline is 30 June.",
            sources=[Citation(3, 14, "Exam notice", "https://bkbck.edu.in/exam.pdf", 2, "Excerpt")],
            confidence="high",
        )

    monkeypatch.setattr(
        "backend.routes.chat.answer_question",
        make_answer,
    )
    client = create_app().test_client()

    response = client.post(
        "/api/v1/chat",
        json={"question": "When is the deadline?", "session_id": "session-1"},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["session_id"] == "session-1"
    assert payload["conversation_id"]
    assert payload["answer"] == "The deadline is 30 June."
    assert payload["sources"] == [
        {
            "document_id": 3,
            "title": "Exam notice",
            "url": "https://bkbck.edu.in/exam.pdf",
            "page": 2,
            "snippet": "Excerpt",
            "source_type": "official",
            "record_id": None,
            "category": None,
            "metadata": {},
        }
    ]
    assert payload["confidence"] == "high"

    history = client.get(
        "/api/v1/conversations?session_id=session-1"
    ).get_json()
    assert history["conversations"][0]["id"] == payload["conversation_id"]
    reopened = client.get(
        f"/api/v1/conversations/{payload['conversation_id']}?session_id=session-1"
    ).get_json()
    assert [message["role"] for message in reopened["conversation"]["messages"]] == [
        "user",
        "assistant",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"question": ""},
        {"question": 123},
        {"question": "x" * 2001},
        {"question": "Valid?", "session_id": ""},
        {"question": "Valid?", "session_id": 3},
        {"question": "Valid?", "conversation_id": ""},
        {"question": "Valid?", "conversation_id": 3},
    ],
)
def test_chat_endpoint_rejects_invalid_requests(payload):
    client = create_app().test_client()

    response = (
        client.post("/api/v1/chat")
        if payload is None
        else client.post("/api/v1/chat", json=payload)
    )

    assert response.status_code == 400
    assert response.get_json()["success"] is False


def test_chat_endpoint_reports_unavailable_retrieval(monkeypatch):
    def fail_retrieval(_question):
        assert _question == "Question?"
        raise VectorIndexError("Index is missing.")

    monkeypatch.setattr("backend.routes.chat.answer_question", fail_retrieval)
    client = create_app().test_client()

    response = client.post("/api/v1/chat", json={"question": "Question?"})

    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "CHAT_UNAVAILABLE"
