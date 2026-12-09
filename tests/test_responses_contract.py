# SPDX-License-Identifier: AGPL-3.0-only
"""Responses tool_choice must not be accepted when there is no tool to choose."""
import pytest

from kindi.api import responses


def _body(**extra):
    body = {"model": "test", "input": "hello"}
    body.update(extra)
    return body


def test_required_tool_choice_without_tools_is_rejected():
    with pytest.raises(ValueError, match="requires at least one tool"):
        responses.to_chat(_body(tool_choice="required"))


def test_named_tool_choice_with_empty_tools_is_rejected():
    with pytest.raises(ValueError, match="requires at least one tool"):
        responses.to_chat(_body(tools=[], tool_choice={"type": "function", "name": "get_weather"}))


def test_required_tool_choice_with_tools_translates():
    req = responses.to_chat(_body(
        tools=[{"type": "function", "name": "get_weather",
                "parameters": {"type": "object"}}],
        tool_choice="required",
    ))
    assert req["tool_choice"] == "required"
    assert req["tools"][0]["function"]["name"] == "get_weather"


@pytest.mark.parametrize("choice", ("auto", "none"))
def test_optional_tool_choices_without_tools_stay_allowed(choice):
    req = responses.to_chat(_body(tool_choice=choice))
    assert "tool_choice" not in req
    assert "tools" not in req
