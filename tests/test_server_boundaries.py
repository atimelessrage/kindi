# SPDX-License-Identifier: AGPL-3.0-only
"""Request-boundary checks for content parts and replayed tool calls."""
import pytest

from kindi import chat, server


def _messages(*messages):
    return {"messages": [{"role": "user", "content": "hi"}] + list(messages)}


def test_text_parts_require_text_and_unknown_types_are_rejected():
    for content in (None, "", "   ", [{"type": "text"}], [],
                    [{"type": "input_audio", "input_audio": {}}],
                    [{"type": "text", "text": "   "}]):
        with pytest.raises(server.RequestError, match="content"):
            server._validate_messages_and_tools(
                {"messages": [{"role": "user", "content": content}]})
    server._validate_messages_and_tools(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "ok"}]}]})


def test_tool_arguments_must_decode_to_a_json_object():
    for arguments in ("{bad", "42", "[]", "null"):
        with pytest.raises(server.RequestError, match="arguments"):
            server._validate_messages_and_tools(_messages({
                "role": "assistant", "content": "",
                "tool_calls": [{"function": {"name": "f", "arguments": arguments}}],
            }))
    for arguments in ({"city": "Oslo"}, '{"city": "Oslo"}'):
        server._validate_messages_and_tools(_messages({
            "role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": "f", "arguments": arguments}}],
        }))


def test_stop_sequences_are_bounded_before_generation():
    base = {"messages": [{"role": "user", "content": "hi"}]}
    with pytest.raises(server.RequestError, match="too many sequences"):
        server._validate_request(dict(base, stop=["x"] * (server.MAX_STOP_SEQUENCES + 1)))
    with pytest.raises(server.RequestError, match="stop is too large"):
        server._validate_request(dict(base, stop=["x" * (server.MAX_STOP_BYTES + 1)]))
    # The boundary itself is allowed, and an empty list is still a no-op.
    server._validate_request(dict(base, stop=["x"] * server.MAX_STOP_SEQUENCES))
    server._validate_request(dict(base, stop=[]))


def test_json_body_has_a_node_budget_not_only_a_depth_limit(monkeypatch):
    monkeypatch.setattr(server, "MAX_JSON_NODES", 10)
    with pytest.raises(server.RequestError, match="too many values"):
        server._parse_json_body((b'{"x": [' + b"0," * 20 + b"0]}"))


def test_internal_history_with_non_object_arguments_does_not_crash():
    with pytest.warns(RuntimeWarning, match="no parameters"):
        body, _ = chat.render([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "f", "arguments": "42"}}]},
        ])
    assert "<tool_call>\n<function=f>\n</function>\n</tool_call>" in body


def test_internal_history_with_invalid_json_arguments_warns():
    """The old fallback was silent; internal history is not silently narrowed to no parameters."""
    with pytest.warns(RuntimeWarning, match="no parameters"):
        body, _ = chat.render([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]},
        ])
    assert "<function=f>" in body
