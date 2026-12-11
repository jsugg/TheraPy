"""Typed fixture input shared by the replay and corpus gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from therapy.observability.interactions import (
    InteractionRecord,
    InteractionRequest,
    InteractionResponse,
    JsonValue,
    Message,
    ProviderNative,
    RetrievedDocument,
    ToolUse,
    TranscriptTurn,
    Truncation,
)
from therapy.observability.model import (
    InteractionOperation,
    InteractionStatus,
    Provider,
)

_FIXTURE = Path("tests/data/observability/interactions/ollama_success.json")


def as_object(value: object, label: str) -> dict[str, object]:
    assert isinstance(value, dict), f"{label} must be an object"
    mapping = cast(dict[object, object], value)
    assert all(isinstance(key, str) for key in mapping), label
    return cast(dict[str, object], mapping)


def as_json_object(value: object, label: str) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], as_object(value, label))


def as_list(value: object, label: str) -> list[object]:
    assert isinstance(value, list), f"{label} must be a list"
    return cast(list[object], value)


def as_text(value: object, label: str) -> str:
    assert isinstance(value, str), f"{label} must be text"
    return value


def _integer(value: object, label: str) -> int:
    assert isinstance(value, int), label
    assert not isinstance(value, bool), label
    return value


def _number(value: object, label: str) -> float:
    assert isinstance(value, int | float), label
    assert not isinstance(value, bool), label
    return float(value)


def load_fixture(repo_root: Path) -> dict[str, object]:
    raw: object = json.loads((repo_root / _FIXTURE).read_text(encoding="utf-8"))
    return as_object(raw, str(_FIXTURE))


def _request(payload: dict[str, object]) -> InteractionRequest:
    messages = tuple(
        Message(
            role=as_text(row.get("role"), "message.role"),
            content=as_text(row.get("content"), "message.content"),
        )
        for row in (
            as_object(item, "request.messages item")
            for item in as_list(payload.get("messages"), "request.messages")
        )
    )
    transcript = tuple(
        TranscriptTurn(
            role=as_text(row.get("role"), "transcript.role"),
            language=as_text(row.get("language"), "transcript.language"),
            modality=as_text(row.get("modality"), "transcript.modality"),
            text=as_text(row.get("text"), "transcript.text"),
        )
        for row in (
            as_object(item, "request.transcript item")
            for item in as_list(payload.get("transcript"), "request.transcript")
        )
    )
    retrieved = tuple(
        RetrievedDocument(
            source_type=as_text(row.get("source_type"), "document.source_type"),
            source_id=as_text(row.get("source_id"), "document.source_id"),
            anchor=as_text(row.get("anchor"), "document.anchor"),
            score=_number(row.get("score"), "document.score"),
            rank=_integer(row.get("rank"), "document.rank"),
            text=as_text(row.get("text"), "document.text"),
        )
        for row in (
            as_object(item, "request.retrieved_documents item")
            for item in as_list(
                payload.get("retrieved_documents"), "request.retrieved_documents"
            )
        )
    )
    tools: list[ToolUse] = []
    for value in as_list(payload.get("tools"), "request.tools"):
        tool = as_object(value, "tool")
        arguments = tool.get("arguments")
        tools.append(
            ToolUse(
                definition=as_json_object(tool.get("definition"), "tool.definition"),
                arguments=None
                if arguments is None
                else as_json_object(arguments, "tool.arguments"),
                authorization_outcome=as_text(
                    tool.get("authorization_outcome"), "tool.authorization_outcome"
                ),
            )
        )
    response_schema = payload.get("response_schema")
    truncation = as_object(payload.get("truncation"), "request.truncation")
    memory_notes = tuple(
        as_text(item, "request.memory_notes item")
        for item in as_list(payload.get("memory_notes"), "request.memory_notes")
    )
    context_order = tuple(
        as_text(item, "request.context_order item")
        for item in as_list(payload.get("context_order"), "request.context_order")
    )
    return InteractionRequest(
        system_instructions=as_text(
            payload.get("system_instructions"), "request.system_instructions"
        ),
        messages=messages,
        transcript=transcript,
        memory_notes=memory_notes,
        retrieved_documents=retrieved,
        tools=tuple(tools),
        parameters=as_json_object(payload.get("parameters"), "request.parameters"),
        response_schema=None
        if response_schema is None
        else as_json_object(response_schema, "response_schema"),
        context_order=context_order,
        truncation=Truncation(
            applied=bool(truncation.get("applied")),
            dropped_messages=_integer(
                truncation.get("dropped_messages"), "truncation.dropped_messages"
            ),
        ),
    )


def started_record(fixture: dict[str, object]) -> InteractionRecord:
    record = as_object(fixture.get("record"), "fixture.record")
    request = as_object(record.get("request"), "fixture.record.request")
    native = as_object(record.get("provider_native"), "fixture.record.provider_native")
    session_id = record.get("session_id")
    turn_id = record.get("turn_id")
    assert session_id is None or isinstance(session_id, str)
    assert turn_id is None or isinstance(turn_id, int)
    return InteractionRecord(
        interaction_id=as_text(record.get("interaction_id"), "record.interaction_id"),
        trace_id=as_text(record.get("trace_id"), "record.trace_id"),
        span_id=as_text(record.get("span_id"), "record.span_id"),
        operation=InteractionOperation(
            as_text(record.get("operation"), "record.operation")
        ),
        provider=Provider(as_text(record.get("provider"), "record.provider")),
        requested_model=as_text(
            record.get("requested_model"), "record.requested_model"
        ),
        actual_model=as_text(record.get("actual_model"), "record.actual_model"),
        prompt_template_version=as_text(
            record.get("prompt_template_version"), "record.prompt_template_version"
        ),
        request=_request(request),
        response=InteractionResponse(),
        stream=(),
        error=None,
        provider_native=ProviderNative(
            request=as_json_object(native.get("request"), "provider_native.request"),
            extra={
                key: value
                for key, value in as_json_object(native, "native").items()
                if key
                not in {
                    "request",
                    "ordered_events",
                    "terminal_response",
                    "terminal_error",
                }
            },
        ),
        language=as_text(record.get("language"), "record.language"),
        modality=as_text(record.get("modality"), "record.modality"),
        build_version=as_text(record.get("build_version"), "record.build_version"),
        policy_version=as_text(record.get("policy_version"), "record.policy_version"),
        config_version=as_text(record.get("config_version"), "record.config_version"),
        started_at=as_text(record.get("started_at"), "record.started_at"),
        completed_at=None,
        status=InteractionStatus.STARTED,
        session_id=session_id,
        turn_id=turn_id,
    )
