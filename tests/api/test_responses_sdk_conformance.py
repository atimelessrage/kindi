# SPDX-License-Identifier: AGPL-3.0-only
"""Official OpenAI SDK conformance for `POST /v1/responses`.

The chat conformance suite already drives the live server with the OpenAI
client. This file pins the Responses dialect: the SDK's non-streaming model,
its stream context manager, streaming and non-streaming function calls, and
the error envelope for a stateless field the adapter refuses. The shared
`openai_client` fixture reads `KINDI_API_KEY` when `KINDI_API_URL` points at a
protected server; otherwise the `api_server` fixture serves the real FastAPI
app with the scripted engine.
"""
import pytest
from openai import BadRequestError

_TOOL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"},
}
_TOOLS = [{"type": "function", "name": "get_weather",
           "parameters": {"type": "object"}}]


@pytest.fixture()
def tool_call(stub):
    """A scripted function call on the stub, reset after the test."""
    stub.tool_calls = [_TOOL]
    yield
    stub.tool_calls = []


def test_non_streaming_responses_object_parses_in_the_sdk(openai_client, api_server):
    response = openai_client.responses.create(
        model="kindi-fake", input="hello", max_output_tokens=16)
    assert response.object == "response"
    assert response.status in ("completed", "incomplete")
    assert isinstance(response.id, str) and response.id.startswith("resp_")
    assert isinstance(response.model, str) and response.model
    assert response.output_text
    assert response.output[0].type == "message"
    content = response.output[0].content[0]
    assert content.type == "output_text"
    assert content.annotations == []
    assert response.usage is not None
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0
    assert response.usage.total_tokens == (response.usage.input_tokens
                                           + response.usage.output_tokens)
    details = response.usage.input_tokens_details
    assert details is not None
    _base_url, stub_engine = api_server
    if stub_engine is not None:
        assert response.status == "completed"
        assert response.usage.input_tokens == 4
        assert response.usage.output_tokens == 3
        assert response.usage.total_tokens == 7
        assert details.cached_tokens == 2


def test_the_sdk_stream_context_yields_responses_events(openai_client):
    with openai_client.responses.stream(model="kindi-fake", input="hello") as stream:
        events = list(stream)
        final = stream.get_final_response()
    kinds = [event.type for event in events]
    assert kinds[0] == "response.created"
    assert "response.output_text.delta" in kinds
    assert kinds[-1] == "response.completed"
    assert any(getattr(event, "delta", None) for event in events)
    assert final.object == "response" and final.output_text


def test_a_responses_function_call_parses_as_a_tool_call(openai_client, tool_call):
    response = openai_client.responses.create(
        model="kindi-fake", input="weather?", tools=_TOOLS)
    calls = [item for item in response.output if item.type == "function_call"]
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == "{\"city\": \"Paris\"}"


def test_a_streamed_function_call_parses_through_the_sdk(openai_client, tool_call):
    with openai_client.responses.stream(
            model="kindi-fake", input="weather?", tools=_TOOLS) as stream:
        events = list(stream)
        final = stream.get_final_response()
    kinds = [event.type for event in events]
    assert "response.function_call_arguments.delta" in kinds
    assert "response.function_call_arguments.done" in kinds
    deltas = [event.delta for event in events
              if event.type == "response.function_call_arguments.delta"]
    assert "".join(deltas) == _TOOL["function"]["arguments"]
    calls = [item for item in final.output if item.type == "function_call"]
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == "{\"city\": \"Paris\"}"


def test_the_sdk_surfaces_a_stateless_field_refusal(openai_client):
    with pytest.raises(BadRequestError) as caught:
        openai_client.responses.create(
            model="kindi-fake", input="hello", previous_response_id="resp_previous")
    assert caught.value.status_code == 400
    error = caught.value.body
    assert error["type"] == "invalid_request_error"
    assert error["param"] is None
    assert "previous_response_id" in error["message"]
