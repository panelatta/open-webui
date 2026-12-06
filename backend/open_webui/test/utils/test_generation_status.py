import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from open_webui.utils.generation_status import (
    GenerationStatus,
    default_effort,
    explicit_effort,
    merge_generation_status,
    start_generation_status,
)
from open_webui.utils.middleware import (
    MESSAGE_REPLAY_KEYS,
    load_messages_from_db,
    process_messages_with_output,
)
from open_webui.utils.post_chat_memory import _compact_messages


UNKNOWN = ("confirming…", None, "pending")
UNREPORTED = ("provider default (level not reported)", None, "not_reported")
REQUEST = ("high", "high", "request")
CATALOG = ("high (provider default)", "high", "provider_default")
NO_REASONING = ("none", "none", "not_applicable")
REPORTED = ("xhigh", "xhigh", "response")
UNAVAILABLE = ("unconfirmed", None, "unavailable")
CLAUDE = {"thinking": {"levels": ["low", "medium", "high", "xhigh", "max"]}}


def assert_updates(emitter, model, *expected):
    assert emitter.await_count == len(expected)
    for call, (state, done) in zip(emitter.await_args_list, expected):
        label, effort, source = state
        data = call.args[0]["data"]
        assert data["id"] == "generation-config:m1"
        assert data["description"] == f"{model} · reasoning: {label}"
        assert data["reasoning_effort"] == effort
        assert data["reasoning_effort_source"] == source
        if done is None:
            assert "done" not in data
        else:
            assert data["done"] is done


async def stream_lines(lines):
    for line in lines:
        yield line


def frame(event):
    return [f"data: {json.dumps(event)}\n", "\n"]


async def forwarded_lines(status, lines, *, is_responses):
    stream = status.wrap(stream_lines(lines), is_responses=is_responses)
    for index, line in enumerate(lines):
        assert await anext(stream) == line
        yield index
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


@pytest.mark.asyncio
@pytest.mark.parametrize("report", ["created", "completed", None])
@pytest.mark.parametrize(
    "params,catalog,initial,middle",
    [
        ({}, CLAUDE, UNKNOWN, UNREPORTED),
        ({"reasoning": {"effort": "high"}}, CLAUDE, REQUEST, REQUEST),
        ({}, {"thinking": {"levels": ["high"], "default_level": "high"}}, CATALOG, CATALOG),
        ({}, {"supported_parameters": []}, NO_REASONING, NO_REASONING),
    ],
    ids=["unspecified", "requested", "catalog-default", "no-reasoning"],
)
async def test_responses_wire_sequence(report, params, catalog, initial, middle):
    model = "gpt-6.2-sol" if report == "created" else "claude-opus-5-5"
    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": model, **params}, catalog)
    await status.publish(False)
    expected = [(initial, False)]
    lines = []
    for kind in ("created", "in_progress", "output_text.delta", "completed"):
        event = {"type": f"response.{kind}"}
        if kind == "output_text.delta":
            event["delta"] = "hi"
        else:
            event["response"] = {"model": model}
            if kind == report:
                event["response"]["reasoning"] = {"effort": "xhigh"}
        lines.extend(frame(event))

    assert_updates(emitter, model, *expected)
    async for index in forwarded_lines(status, lines, is_responses=True):
        if index == 0:
            expected.append((REPORTED, True) if report == "created" else (middle, None))
        elif index == 6 and report != "created":
            expected.append((REPORTED if report else middle, True))
        assert_updates(emitter, model, *expected)
    await status.finish()
    assert_updates(emitter, model, *expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("report", ["first", "last", None])
async def test_chat_wire_sequence(report):
    model = "chat-model"
    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": model}, {})
    await status.publish(False)
    first = {"object": "chat.completion.chunk", "choices": [{"delta": {"role": "assistant"}}]}
    text_delta = {"content": '{"effort":"high"}', "reasoning_effort": "high"}
    text = {"choices": [{"delta": text_delta}]}
    usage = {"choices": [], "usage": {"total_tokens": 19}}
    if report == "first":
        first["reasoning_effort"] = "xhigh"
    elif report == "last":
        usage["output_config"] = {"effort": "xhigh"}
    lines = [line for event in (first, text, usage) for line in frame({"model": model, **event})]
    expected = [(UNKNOWN, False)]
    async for index in forwarded_lines(status, lines, is_responses=False):
        if index == 0:
            expected.append((REPORTED, True) if report == "first" else (UNREPORTED, None))
        elif index == 4 and report == "last":
            expected.append((REPORTED, True))
        assert_updates(emitter, model, *expected)
    if report is None:
        expected.append((UNREPORTED, True))
    await status.finish()
    assert_updates(emitter, model, *expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_responses", [True, False])
@pytest.mark.parametrize("requested", [True, False])
@pytest.mark.parametrize("reported", [True, False])
async def test_nonstreaming_skips_intermediate_status(is_responses, requested, reported):
    model = "model"
    emitter = AsyncMock()
    params = {"reasoning_effort": "high"} if requested else {}
    status = GenerationStatus(emitter, "m1", {"model": model, **params}, {})
    await status.publish(False)
    result = {"object": "response", "output": []} if is_responses else {"choices": []}
    if reported:
        result["reasoning"] = {"effort": "xhigh"}
    await status.observe(result, is_responses=is_responses, final=True)
    fallback = REQUEST if requested else UNREPORTED
    expected = [(REQUEST if requested else UNKNOWN, False), (REPORTED if reported else fallback, True)]
    assert_updates(emitter, model, *expected)
    await status.finish()
    assert_updates(emitter, model, *expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize("report", [True, False])
async def test_first_valid_event_is_multiline_completed(binary, report):
    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": "model"}, {})
    await status.publish(False)
    lines = [
        "data: bad\n", "\n",
        'data: {"type":"response.completed",\n', 'data: "response":\n',
        'data: {"reasoning_effort":"xhigh"}}\n' if report else "data: {}}\n", "\n",
    ]
    if binary:
        lines = [line.encode() for line in lines]
    expected = [(UNKNOWN, False), (REPORTED if report else UNREPORTED, True)]
    async for index in forwarded_lines(status, lines, is_responses=True):
        assert_updates(emitter, "model", *(expected[:1] if index < 4 else expected))
    assert_updates(emitter, "model", *expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_responses", [True, False])
async def test_late_report_after_many_unparsed_deltas(monkeypatch, is_responses):
    from open_webui.utils import generation_status

    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": "model"}, {})
    if is_responses:
        first = {"type": "response.in_progress", "response": {}}
        delta = {"type": "response.output_text.delta", "delta": "hello"}
        late = ['data: {"type":"response.completed",\n', 'data: "response":{"reasoning_effort":"xhigh"}}\n']
    else:
        first = {"choices": []}
        delta = {"choices": [{"delta": {"content": "hi"}}]}
        late = ['data: {"choices":[],\n', 'data: "reasoning_effort":"xhigh"}\n']
    lines = frame(first) + frame({**delta, "model": "model"}) * 256 + late + ["\n"]
    loads = Mock(wraps=json.loads)
    monkeypatch.setattr(generation_status, "json", SimpleNamespace(loads=loads))
    await status.publish(False)
    async for index in forwarded_lines(status, lines, is_responses=is_responses):
        if index < len(lines) - 3:
            assert loads.call_count == 1
    assert loads.call_count == 2
    assert_updates(emitter, "model", (UNKNOWN, False), (UNREPORTED, None), (REPORTED, True))


@pytest.mark.asyncio
async def test_late_report_after_deltas_without_blank_lines(monkeypatch):
    from open_webui.utils import generation_status

    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": "model"}, {})
    first = 'data: {"type":"response.created","response":{}}\n'
    delta = 'data: {"type":"response.output_text.delta","delta":"hello"}\n'
    late = 'data: {"type":"response.completed","response":{"reasoning_effort":"xhigh"}}\n'
    lines = [first] + [delta] * 256 + [late]
    loads = Mock(wraps=json.loads)
    monkeypatch.setattr(generation_status, "json", SimpleNamespace(loads=loads))
    await status.publish(False)
    async for index in forwarded_lines(status, lines, is_responses=True):
        assert status.pending == ""
        if index < len(lines) - 1:
            assert loads.call_count == 1
        else:
            assert loads.call_count == 2
            assert_updates(emitter, "model", (UNKNOWN, False), (UNREPORTED, None), (REPORTED, True))


@pytest.mark.asyncio
async def test_close_after_role_chunk_keeps_last_supported_status():
    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": "model"}, {})
    await status.publish(False)
    closed = []

    async def stream():
        try:
            yield "event: error\n"
            yield 'data: {"choices":[],"reasoning_effort":"high"}\n'
            yield "\n"
            assert_updates(emitter, "model", (UNKNOWN, False))
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
        finally:
            closed.append(True)

    wrapped = status.wrap(stream(), is_responses=False)
    async for line in wrapped:
        if '"role"' in line:
            break
    assert_updates(emitter, "model", (UNKNOWN, False), (UNREPORTED, None))
    await wrapped.aclose()
    await status.finish()
    assert closed == [True]
    assert_updates(emitter, "model", (UNKNOWN, False), (UNREPORTED, None), (UNREPORTED, True))


@pytest.mark.parametrize(
    "payload,effort",
    [
        ({"reasoning": {"effort": "max", "summary": "auto"}}, "max"),
        ({"reasoning_effort": "xhigh"}, "xhigh"),
        ({"output_config": {"effort": "high"}}, "high"),
        ({"thinking": {"type": "enabled", "budget_tokens": 2048}}, "budget:2048"),
        ({"reasoning": {"enabled": False}}, "none"),
        ({}, None),
    ],
)
def test_effective_request_controls(payload, effort):
    assert explicit_effort(payload) == effort


@pytest.mark.parametrize(
    "model,effort",
    [
        (
            {
                "reasoning": {
                    "supported_efforts": ["low", "high"],
                    "default_effort": "high",
                }
            },
            "high",
        ),
        ({"reasoning": {"supported_efforts": ["low"], "default_effort": "high"}}, None),
        (
            {
                "thinking": {"levels": ["medium", "high"]},
                "default_reasoning_level": "medium",
            },
            "medium",
        ),
        ({"thinking": {"levels": ["low"]}}, None),
    ],
)
def test_default_requires_provider_evidence(model, effort):
    assert default_effort(model) == effort


@pytest.mark.asyncio
async def test_response_created_resolves_actual_unspecified_default_without_changing_request():
    emitter = AsyncMock()
    payload = {"model": "gpt-6-astra", "messages": [{"role": "user", "content": "Hi"}]}
    before = deepcopy(payload)
    status = GenerationStatus(
        emitter, "m1", payload, {"thinking": {"levels": ["low", "medium", "high"]}}
    )
    await status.publish(False)
    initial = emitter.call_args.args[0]["data"]
    assert initial["reasoning_effort"] is None and initial["done"] is False
    await status.observe(
        {
            "type": "response.created",
            "response": {"model": "gpt-6-astra", "reasoning": {"effort": "medium"}},
        },
        is_responses=True,
    )
    final = emitter.call_args.args[0]["data"]
    assert final["reasoning_effort"] == "medium"
    assert final["reasoning_effort_source"] == "response"
    assert final["done"] is True
    assert final["id"] == initial["id"]
    assert "medium" in final["description"]
    assert payload == before
    await status.finish()
    assert emitter.await_count == 2


@pytest.mark.asyncio
async def test_response_overrides_requested_effort_and_reports_actual_base_model():
    emitter = AsyncMock()
    status = GenerationStatus(
        emitter, "m1", {"model": "alias", "reasoning_effort": "xhigh"}, {}
    )
    await status.observe(
        {
            "type": "response.created",
            "response": {"model": "real-model", "reasoning": {"effort": "high"}},
        },
        is_responses=True,
    )
    data = emitter.call_args.args[0]["data"]
    assert (
        data["base_model"] == "real-model" and data["requested_base_model"] == "alias"
    )
    assert (
        data["reasoning_effort"] == "high"
        and data["reasoning_effort_source"] == "response"
    )


@pytest.mark.asyncio
async def test_chat_completions_default_is_concrete_and_labeled_without_mutation():
    payload = {"model": "anthropic/claude-sonnet-5", "messages": []}
    emitter = AsyncMock()
    status = GenerationStatus(
        emitter,
        "m1",
        payload,
        {"reasoning": {"supported_efforts": ["high", "low"], "default_effort": "high"}},
    )
    await status.publish(False)
    await status.finish()
    data = emitter.call_args.args[0]["data"]
    assert data["reasoning_effort"] == "high"
    assert data["reasoning_effort_source"] == "provider_default"
    assert "high (provider default)" in data["description"]
    assert "reasoning" not in payload and "reasoning_effort" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,effort,source",
    [
        (
            {"id": "openai/gpt-4o", "supported_parameters": ["temperature"]},
            "none",
            "not_applicable",
        ),
        ({"id": "unknown"}, None, "unavailable"),
    ],
)
async def test_no_reasoning_and_unconfirmed_are_distinct(model, effort, source):
    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": model["id"]}, model)
    await status.finish()
    data = emitter.call_args.args[0]["data"]
    assert data["reasoning_effort"] == effort
    assert data["reasoning_effort_source"] == source
    assert data["done"] is True
    if effort is None:
        assert "unconfirmed" in data["description"]


@pytest.mark.asyncio
async def test_stream_bytes_remain_identical_and_actual_effort_is_emitted_before_content():
    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": "gpt-6-astra"}, {})
    lines = [
        b"event: response.created\n",
        b'data: {"type":"response.created","response":{"model":"gpt-6-astra","reasoning":{"effort":"medium"}}}\n',
        b"\n",
        b'data: {"type":"response.output_text.delta","delta":"42"}\n',
        b"\n",
    ]
    closed = []

    async def stream():
        try:
            for line in lines:
                if b"output_text.delta" in line:
                    assert (
                        emitter.call_args.args[0]["data"]["reasoning_effort"]
                        == "medium"
                    )
                yield line
        finally:
            closed.append(True)

    output = [line async for line in status.wrap(stream(), is_responses=True)]
    assert output == lines and closed == [True]
    assert emitter.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", [True, False])
async def test_stream_error_preserves_error_and_finishes_display(requested):
    emitter = AsyncMock()
    params = {"reasoning_effort": "high"} if requested else {}
    status = GenerationStatus(emitter, "m1", {"model": "unknown", **params}, {})
    await status.publish(False)

    async def stream():
        yield b": keepalive\n"
        for line in [
            "data: [DONE]\n", "\n", "data: {bad}\n", "\n",
            *frame({"type": "error", "reasoning_effort": "xhigh"}),
            *frame({"type": "response.failed", "response": {"reasoning_effort": "xhigh"}}),
        ]:
            yield line
        assert_updates(emitter, "unknown", (REQUEST if requested else UNKNOWN, False))
        raise RuntimeError("upstream disconnected")

    with pytest.raises(RuntimeError, match="upstream disconnected"):
        _ = [line async for line in status.wrap(stream(), is_responses=True)]
    await status.finish()
    assert_updates(
        emitter, "unknown", (REQUEST if requested else UNKNOWN, False),
        (REQUEST if requested else UNAVAILABLE, True),
    )


@pytest.mark.asyncio
async def test_display_failure_does_not_fail_generation():
    status = GenerationStatus(
        AsyncMock(side_effect=RuntimeError("socket gone")),
        "m1",
        {"model": "gpt-6-astra", "reasoning_effort": "high"},
        {},
    )
    await status.publish(False)
    lines = frame({"choices": []}) + frame({"choices": [], "reasoning_effort": "xhigh"})
    assert [line async for line in status.wrap(stream_lines(lines), is_responses=False)] == lines
    await status.finish()
    assert status.done
    assert_updates(
        status.emitter, "gpt-6-astra", (REQUEST, False), (REQUEST, None), (REPORTED, True)
    )


@pytest.mark.asyncio
async def test_finish_is_idempotent_during_final_publish():
    emitter = AsyncMock()
    status = GenerationStatus(emitter, "m1", {"model": "model"}, {})

    async def finish_again(event):
        if event["data"].get("done") and emitter.await_count == 2:
            await status.finish()

    emitter.side_effect = finish_again
    await status.publish(False)
    await status.finish()
    assert_updates(emitter, "model", (UNKNOWN, False), (UNAVAILABLE, True))


def test_status_updates_preserve_other_statuses_and_do_not_duplicate():
    pending = {
        "action": "generation_config",
        "id": "generation-config:m1",
        "done": False,
    }
    final = {**pending, "done": True, "reasoning_effort": "high"}
    search = {"action": "web_search", "done": False}
    history = merge_generation_status([], pending)
    history = merge_generation_status(history, search)
    assert merge_generation_status(history, final) == [final, search]
    assert history == [pending, search]
    assert merge_generation_status(history, search) == [pending, search, search]


@pytest.mark.asyncio
async def test_once_per_message_not_per_tool_retry_or_background_task(monkeypatch):
    from open_webui.socket import main as socket

    emitter = AsyncMock()
    monkeypatch.setattr(socket, "get_event_emitter", AsyncMock(return_value=emitter))
    request = SimpleNamespace(
        state=SimpleNamespace(metadata={"user_id": "u", "chat_id": "c"})
    )
    metadata = {"user_id": "u", "chat_id": "c", "message_id": "m1"}
    payload = {"model": "gpt-6-astra", "reasoning_effort": "high"}
    assert await start_generation_status(request, metadata, payload, {}) is not None
    assert await start_generation_status(request, metadata, payload, {}) is None
    assert (
        await start_generation_status(
            request, {**metadata, "task": "title"}, payload, {}
        )
        is None
    )
    assert (
        await start_generation_status(
            request, {**metadata, "internal": True}, payload, {}
        )
        is None
    )
    assert await start_generation_status(request, {}, payload, {}) is None
    assert (
        await start_generation_status(
            request, {**metadata, "message_id": "regenerated"}, payload, {}
        )
        is not None
    )
    assert emitter.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("first_reported", [True, False])
async def test_model_fallback_republishes_under_the_same_id(monkeypatch, first_reported):
    from open_webui.socket import main as socket

    emitter = AsyncMock()
    monkeypatch.setattr(socket, "get_event_emitter", AsyncMock(return_value=emitter))
    request = SimpleNamespace(
        state=SimpleNamespace(metadata={"user_id": "u", "chat_id": "c"})
    )
    metadata = {"user_id": "u", "chat_id": "c", "message_id": "m1"}
    first = await start_generation_status(
        request, metadata, {"model": "gpt-6.2-sol"}, {}
    )
    response = {"reasoning_effort": "xhigh"} if first_reported else {}
    await first.observe({"type": "response.created", "response": response}, is_responses=True)
    prior = (REPORTED, True) if first_reported else (UNREPORTED, None)
    assert_updates(emitter, "gpt-6.2-sol", (UNKNOWN, False), prior)
    # Same base again (a tool round or retry): nothing new.
    assert (
        await start_generation_status(request, metadata, {"model": "gpt-6.2-sol"}, {})
        is None
    )
    assert emitter.await_count == 2
    emitter.reset_mock()
    # Fallback to another base: one more status, same ID, naming the new base.
    second = await start_generation_status(
        request, metadata, {"model": "gpt-6.2-astra"}, {}
    )
    assert first is not None and second is not None and first.id == second.id
    shown = emitter.await_args_list[-1].args[0]["data"]
    assert shown["base_model"] == "gpt-6.2-astra" and shown["id"] == first.id
    assert_updates(emitter, "gpt-6.2-astra", (UNKNOWN, False))
    await second.observe({"type": "response.output_text.delta", "delta": "hi"}, is_responses=True)
    await second.observe(
        {"type": "response.completed", "response": {"reasoning_effort": "medium"}},
        is_responses=True,
    )
    await second.finish()
    assert_updates(
        emitter, "gpt-6.2-astra", (UNKNOWN, False), (UNREPORTED, None),
        (("medium", "medium", "response"), True),
    )


@pytest.mark.asyncio
async def test_display_status_is_excluded_from_replay_reasoning_and_memory(monkeypatch):
    from open_webui.utils import middleware

    marker = "DISPLAY_ONLY_BASE_MODEL_REASONING"
    saved = {
        "u1": {"id": "u1", "parentId": None, "role": "user", "content": "hello"},
        "a1": {
            "id": "a1",
            "parentId": "u1",
            "role": "assistant",
            "content": "42",
            "statusHistory": [{"description": marker, "action": "generation_config"}],
        },
    }
    monkeypatch.setattr(
        middleware.Chats, "get_messages_map_by_chat_id", AsyncMock(return_value=saved)
    )
    assert "statusHistory" not in MESSAGE_REPLAY_KEYS
    replay = await load_messages_from_db("chat", "a1")
    assert marker not in json.dumps(replay)
    cleaned = process_messages_with_output(list(saved.values()))
    assert marker not in json.dumps(cleaned)
    assert marker not in _compact_messages(list(saved.values()))
    assert cleaned[-1]["content"] == "42"


@pytest.mark.asyncio
async def test_untrusted_metadata_cannot_emit_to_a_chat(monkeypatch):
    from open_webui.socket import main as socket

    get_emitter = AsyncMock()
    monkeypatch.setattr(socket, "get_event_emitter", get_emitter)
    metadata = {"user_id": "victim", "chat_id": "private", "message_id": "m"}
    for trusted in (
        None,
        {"user_id": "other", "chat_id": "private"},
        {"user_id": "victim", "chat_id": "other"},
    ):
        request = SimpleNamespace(state=SimpleNamespace(metadata=trusted))
        assert (
            await start_generation_status(
                request, metadata, {"model": "gpt-6-astra"}, {}
            )
            is None
        )
    get_emitter.assert_not_awaited()
