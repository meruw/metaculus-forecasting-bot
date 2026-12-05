"""Offline doubles for the ``ROSTER_PROFILE=anthropic_direct`` tests.

Everything here stops at litellm's HTTP handler: the request litellm built for the Anthropic API
is captured, and either the call ends there or a canned response body is handed back. No test
using these opens a connection, and no key in them is real.
"""

import json
from typing import Any

import httpx
import litellm
import pytest
from forecasting_tools import GeneralLlm
from litellm.llms.custom_httpx import http_handler

FAKE_ANT_KEY = "sk-ant-offline-test-not-a-key"  # placeholder, never a credential
FABLE_BARE_MODEL = "claude-fable-5-2"


class RequestCaptured(Exception):
    """Raised by the capturing transport when no canned response was supplied."""


def capture_anthropic_request(
    monkeypatch: pytest.MonkeyPatch, *, response_body: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Replace litellm's async POST with a recorder; returns the dict it fills (url, headers, body).

    With ``response_body`` the transport answers 200 with that JSON, so the caller also exercises
    litellm's response parsing. Without it the transport raises ``RequestCaptured`` (litellm
    re-wraps it), which is enough for a test that only reads the request.
    """
    captured: dict[str, Any] = {}

    async def fake_post(self: object, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
        del self, args
        body = kwargs.get("json") if kwargs.get("json") is not None else kwargs.get("data")
        captured["url"] = url
        captured["headers"] = dict(kwargs.get("headers") or {})
        captured["body"] = json.loads(body) if isinstance(body, (str, bytes)) else body
        if response_body is None:
            raise RequestCaptured
        return httpx.Response(200, json=response_body, request=httpx.Request("POST", url))

    monkeypatch.setattr(http_handler.AsyncHTTPHandler, "post", fake_post)
    # litellm lazily loads a tiktoken encoding on the first Anthropic call, which downloads it on a
    # cold cache; stub it so the tests stay hermetic (the request is captured before it is used).
    monkeypatch.setattr(litellm.main, "_get_encoding", lambda: None)
    return captured


def script_anthropic_responses(
    monkeypatch: pytest.MonkeyPatch, responses: list[tuple[int, dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Answer successive Anthropic POSTs with ``(status, body)`` pairs; returns the request bodies seen.

    An error status goes through litellm's own masked-error raise, as the real handler's ``post``
    does, so the test exercises litellm's exception mapping and not a hand-built exception. The
    last pair repeats when the calls outnumber the script.
    """
    seen: list[dict[str, Any]] = []
    remaining = list(responses)

    async def fake_post(self: object, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
        del self, args
        body = kwargs.get("json") if kwargs.get("json") is not None else kwargs.get("data")
        seen.append(json.loads(body) if isinstance(body, (str, bytes)) else (body or {}))
        status, response_body = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        response = httpx.Response(status, json=response_body, request=httpx.Request("POST", url))
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            await http_handler._raise_masked_async_error(error, stream=False)
        return response

    monkeypatch.setattr(http_handler.AsyncHTTPHandler, "post", fake_post)
    monkeypatch.setattr(litellm.main, "_get_encoding", lambda: None)
    return seen


def anthropic_error_body(error_type: str, message: str) -> dict[str, Any]:
    """The Anthropic API's error envelope."""
    return {"type": "error", "error": {"type": error_type, "message": message}}


async def invoke_and_capture(monkeypatch: pytest.MonkeyPatch, llm: GeneralLlm) -> dict[str, Any]:
    """Invoke ``llm`` once against the recorder and return the captured request."""
    captured = capture_anthropic_request(monkeypatch)
    with pytest.raises(Exception):  # noqa: B017, PT011  # litellm re-wraps the capture sentinel
        await llm.invoke("hello")
    return captured


def web_search_response(
    *, text: str, searches: int, input_tokens: int, output_tokens: int, citations: bool = True
) -> dict[str, Any]:
    """An Anthropic Messages response for one turn that used the server-side web search tool.

    The block sequence is the documented one: thinking, a preamble, the ``server_tool_use`` call,
    its ``web_search_tool_result`` and the cited answer. ``citations=False`` drops the answer's
    citation metadata, and ``searches=0`` drops the search call and its results, as a turn that
    never searched would.
    """
    answer_block: dict[str, Any] = {"type": "text", "text": text}
    if citations:
        answer_block["citations"] = [
            {
                "type": "web_search_result_location",
                "url": "https://example.org/report",
                "title": "Report",
                "encrypted_index": "idx",
                "cited_text": "42",
            }
        ]
    search_blocks: list[dict[str, Any]] = [
        {"type": "server_tool_use", "id": "srvtoolu_fake", "name": "web_search", "input": {"query": "q"}},
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_fake",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.org/report",
                    "title": "Report",
                    "encrypted_content": "enc",
                    "page_age": "2026-11-20",
                }
            ],
        },
    ]
    return {
        "id": "msg_offline_fake",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Searching. "},
            *(search_blocks if searches > 0 else []),
            answer_block,
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "server_tool_use": {"web_search_requests": searches},
        },
    }
