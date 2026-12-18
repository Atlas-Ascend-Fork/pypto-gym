# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""An answer that came as JSON text, where the forced tool call was expected, is read.

Measured on one endpoint with one thinking model, in one run: the lineage agent answered
twice out of three times as the JSON object its prompt asks for ("a single JSON object —
no prose") and the insights agent once out of three as the JSON array its prompt asks for
("a single JSON array of objects") — as content, with no tool call. Each of the three
validated against its agent's own schema. The router dropped all of them ("raw response
had no parsable schema").
"""

import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import pytest

from gigaevo.llm import models as M
from gigaevo.llm.agents.insights import ProgramInsights
from gigaevo.llm.agents.lineage import TransitionInsights

# the router's classes, private to its module
STRUCTURED_ROUTER = getattr(M, "_StructuredOutputRouter")
AUTO_STRUCTURED_ROUTER = getattr(M, "_AutoStructuredOutputRouter")
STRUCTURED_METHOD_CHAIN = getattr(M, "_STRUCTURED_METHOD_CHAIN")


class Lesson(BaseModel):
    strategy: str
    description: str = ""


class Answer(BaseModel):
    insights: list[Lesson] = Field(min_length=1)


# The shape of a recorded lineage answer, shortened: a JSON object as text, an extra key
# on the first item. (The real schema wants at least three insights.)
RECORDED = (
    '{"insights": [{"strategy": "avoidance",'
    ' "description": "Pinned the shapes: specialize when they divide evenly.", "rule": ""},'
    ' {"strategy": "refinement", "description": "The vector tile was enlarged."},'
    ' {"strategy": "imitation", "description": "The compute body is unchanged: keep the vector-only structure."}]}'
)
# The shape of a recorded insights answer, shortened: a JSON array as text, the items being
# what the schema's one list field holds.
RECORDED_ARRAY = (
    '[{"type": "tile_undersize",'
    ' "insight": "The vector tile is small for a memory-bound kernel; ask for a larger one.",'
    ' "tag": "rigid", "severity": "high", "anchor_quote": "VEC_N = 128"},'
    ' {"type": "loop_structure", "insight": "The inner loop runs four times; unroll it.",'
    ' "tag": "harmful", "severity": "medium"}]'
)


class Wrapped:
    """What `with_structured_output(..., include_raw=True)` returns: raw, parsed, error.
    """

    def __init__(self, content, parsed=None):
        self.response = {"raw": AIMessage(content=content), "parsed": parsed, "parsing_error": None}
        self.calls = 0

    def invoke(self, prompt, config=None, **kwargs):
        self.calls += 1
        return self.response

    async def ainvoke(self, prompt, config=None, **kwargs):
        self.calls += 1
        return self.response


class Tracker:
    def __init__(self):
        self.tracked = []

    def track(self, raw, name):
        self.tracked.append(name)


def text_router(wrapped, schema):
    return STRUCTURED_ROUTER([wrapped], ["model"], [1.0], None, Tracker(), schema=schema)


def test_json_text_is_read():
    got = text_router(Wrapped(RECORDED), Answer).invoke("x")
    assert isinstance(got, Answer)
    assert [lesson.strategy for lesson in got.insights] == ["avoidance", "refinement", "imitation"]


def test_the_async_path_reads_it_too():
    wrapped = Wrapped(RECORDED)
    got = asyncio.run(text_router(wrapped, Answer).ainvoke("x"))
    assert isinstance(got, Answer)
    assert wrapped.calls == 1
    assert [lesson.strategy for lesson in got.insights] == ["avoidance", "refinement", "imitation"]


def test_a_fenced_json_answer_is_read():
    got = text_router(Wrapped("```json\n" + RECORDED + "\n```"), Answer).invoke("x")
    assert isinstance(got, Answer)


def test_the_recorded_lineage_answers_validate_against_their_own_schema():
    got = text_router(Wrapped(RECORDED), TransitionInsights).invoke("x")
    assert isinstance(got, TransitionInsights)
    assert len(got.insights) == 3


class Notes(BaseModel):
    notes: list[str]


def test_a_bare_array_is_read_as_the_schemas_one_list_field():
    got = text_router(Wrapped('["first", "second"]'), Notes).invoke("x")
    assert got == Notes(notes=["first", "second"])


def test_the_recorded_insights_answer_validates_against_its_own_schema():
    got = text_router(Wrapped(RECORDED_ARRAY), ProgramInsights).invoke("x")
    assert isinstance(got, ProgramInsights)
    assert len(got.insights) == 2
    assert got.insights[0].severity == "high"


def test_an_async_bare_array_is_read_too():
    got = asyncio.run(text_router(Wrapped(RECORDED_ARRAY), ProgramInsights).ainvoke("x"))
    assert isinstance(got, ProgramInsights) and len(got.insights) == 2


class TwoFields(BaseModel):
    insights: list[Lesson]
    note: str = ""


def test_an_array_for_a_schema_of_more_than_one_field_is_still_an_error():
    with pytest.raises(ValueError, match="no parsable schema"):
        text_router(Wrapped('["first", "second"]'), TwoFields).invoke("x")


def test_an_array_for_a_plain_json_schema_is_still_an_error():
    with pytest.raises(ValueError, match="no parsable schema"):
        text_router(Wrapped('["first", "second"]'), {"type": "object"}).invoke("x")


def test_prose_is_still_an_error():
    with pytest.raises(ValueError, match="no parsable schema"):
        text_router(Wrapped("Here are the insights.\n" + RECORDED), Answer).invoke("x")


def test_json_outside_the_schema_is_still_an_error():
    with pytest.raises(ValueError, match="no parsable schema"):
        text_router(Wrapped('{"other": 1}'), Answer).invoke("x")


def test_json_that_breaks_a_constraint_is_still_an_error():
    with pytest.raises(ValueError, match="no parsable schema"):
        text_router(Wrapped('{"insights": []}'), Answer).invoke("x")


def test_broken_json_is_still_an_error():
    with pytest.raises(ValueError, match="no parsable schema"):
        text_router(Wrapped('{"insights": ['), Answer).invoke("x")


def test_a_tool_call_is_returned_as_before():
    parsed = Answer(insights=[Lesson(strategy="imitation")])
    wrapped = Wrapped(RECORDED, parsed)
    got = text_router(wrapped, Answer).invoke("x")
    assert got is parsed
    assert wrapped.calls == 1


def test_without_a_schema_nothing_is_read():
    with pytest.raises(ValueError, match="no parsable schema"):
        text_router(Wrapped(RECORDED), None).invoke("x")


def test_a_plain_json_schema_is_read_as_json():
    got = text_router(Wrapped('{"insights": []}'), {"type": "object"}).invoke("x")
    assert got == {"insights": []}


def test_an_empty_answer_is_still_an_error():
    with pytest.raises(ValueError, match="no parsable schema"):
        text_router(Wrapped(""), Answer).invoke("x")


class FakeModel:
    """A chat model whose structured output is a canned wrapped runnable.
    """

    def __init__(self, content):
        self.content = content
        self.kwargs = None

    def with_structured_output(self, schema, **kwargs):
        self.kwargs = (schema, kwargs)
        return Wrapped(self.content)


def base_router(method):
    """A MultiModelRouter with one FakeModel, built without its network-facing constructor.
    """
    router = M.MultiModelRouter.__new__(M.MultiModelRouter)
    model = FakeModel(RECORDED)
    router.models = [model]
    router.model_names = ["model"]
    router.probabilities = [1.0]
    private = {
        "_structured_output_method": method,
        "_langfuse": None,
        "_tracker": Tracker(),
        "_task_model_map": None,
        "_io_dump": None,
        "_max_concurrent": None,
        "_semaphore": None,
        "_negotiated_method": {},
    }
    for name, value in private.items():
        setattr(router, name, value)
    return router, model


def test_the_pinned_method_carries_the_schema_to_the_router():
    router, model = base_router("function_calling")
    structured = router.with_structured_output(Answer)
    assert isinstance(structured, STRUCTURED_ROUTER)
    assert getattr(structured, "_schema") is Answer
    assert isinstance(structured.invoke("x"), Answer)
    assert model.kwargs[1].get("method") == "function_calling" and model.kwargs[1].get("include_raw") is True


def test_the_negotiated_methods_carry_the_schema_too():
    router, _ = base_router("auto")
    structured = router.with_structured_output(Answer)
    assert isinstance(structured, AUTO_STRUCTURED_ROUTER)
    for method in STRUCTURED_METHOD_CHAIN:
        bound = getattr(structured, "_bound_router")(router.models[0], "model", method)
        assert getattr(bound, "_schema") is Answer
        assert isinstance(bound.invoke("x"), Answer)


class Endpoint(BaseHTTPRequestHandler):
    """A loopback OpenAI-protocol endpoint that answers with text — never a tool call.
    """

    def log_message(self, *args):
        pass

    def list_models(self):
        self._send({"object": "list", "data": [{"id": "fake-model", "object": "model"}]})

    def complete(self):
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        self.server.requests.append(request)
        self._send({
            "id": "chatcmpl-fake", "object": "chat.completion", "created": 0, "model": "fake-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": self.server.answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


# the names the base class dispatches a request to
setattr(Endpoint, "do_GET", Endpoint.list_models)
setattr(Endpoint, "do_POST", Endpoint.complete)


def through_the_engine_path(answer, schema):
    """The router the engine builds — the chat model's own structured output, a forced tool call.
    """
    server = HTTPServer(("127.0.0.1", 0), Endpoint)
    server.requests = []
    server.answer = answer
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        chat = ChatOpenAI(
            model="fake-model", api_key="dummy", max_retries=0,
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )
        router = M.MultiModelRouter([chat], [1.0], structured_output_method="function_calling")
        got = router.with_structured_output(schema).invoke([HumanMessage(content="Analyse it.")])
        return got, server.requests
    finally:
        server.shutdown()
        server.server_close()


def test_through_the_chat_model_an_object_answer_is_read():
    got, requests = through_the_engine_path(RECORDED, TransitionInsights)
    assert isinstance(got, TransitionInsights) and len(got.insights) == 3
    # the request forced the tool call, as the engine does, and the answer came without one
    assert requests[0]["tool_choice"]["type"] == "function"
    assert isinstance(requests[0]["tool_choice"]["function"], dict)


def test_through_the_chat_model_an_array_answer_is_read():
    got, requests = through_the_engine_path(RECORDED_ARRAY, ProgramInsights)
    assert isinstance(got, ProgramInsights) and len(got.insights) == 2
    assert requests[0]["tool_choice"]["type"] == "function"
