# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""The profile-guided search sends with the model `run.py` composes for it, verbatim.
"""

import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import threading

from hydra import compose, initialize_config_dir
from langchain_core.messages import HumanMessage
import pytest

from gigaevo.config.resolvers import register_resolvers
from gigaevo.npu.rewrite_search import model_from_config

ROOT = Path(__file__).resolve().parents[2]
PROBLEM = "pypto_kernelbench_l2_84_gemm_batchnorm_scaling_softmax"
DEAD_ENDPOINT = "http://127.0.0.1:9/v1"  # the preset's default: nothing listens there


def model_node(*overrides):
    """The first model of the config `run.py` composes for this launch line.
    """
    register_resolvers()
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        return compose(
            config_name="config",
            overrides=[
                f"problem.name={PROBLEM}",
                "pipeline=pypto_tune",
                "memory=none",
                *overrides,
            ],
        ).llm.models[0]


@pytest.fixture
def endpoint(monkeypatch):
    """A loopback OpenAI-protocol endpoint that records what it is asked.

    Everything else is unreachable: the only proxy points at a dead port.
    """
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self):
            size = int(self.headers["Content-Length"])
            asked.append((self.path, json.loads(self.rfile.read(size))))
            body = json.dumps(
                {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "chosen-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "{}"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    # the name the base class dispatches a POST to
    setattr(Handler, "do_POST", Handler.answer)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", asked
    server.shutdown()
    server.server_close()


def test_the_model_is_the_configured_one_and_its_request_goes_out(endpoint):
    base_url, asked = endpoint
    model, settings = model_from_config(
        model_node(
            "llm=api",
            "model_name=chosen-model",
            f"llm_base_url={base_url}",
            "llm_reasoning_effort=high",
            "max_tokens=4321",
        )
    )
    asyncio.run(model.ainvoke([HumanMessage("hi")]))
    body = asked[-1][1]
    assert body["model"] == "chosen-model"
    assert body["reasoning_effort"] == "high"
    assert body["max_completion_tokens"] == 4321
    assert settings["model"] == "chosen-model"
    assert settings["extra_body"] == {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
    }
    assert "api_key" not in settings


def test_an_override_inside_the_model_node_reaches_the_request(endpoint):
    """Anything the launch line sets on the model node itself is not filtered out.
    """
    base_url, asked = endpoint
    model, settings = model_from_config(
        model_node(
            "llm=api",
            "model_name=chosen-model",
            f"llm_base_url={base_url}",
            "llm.models.0.extra_body.thinking.type=disabled",
        )
    )
    asyncio.run(model.ainvoke([HumanMessage("hi")]))
    assert asked[-1][1]["thinking"] == {"type": "disabled"}
    assert settings["extra_body"]["thinking"] == {"type": "disabled"}


def test_the_endpoint_is_the_key_s_own_url_from_the_environment(endpoint, monkeypatch):
    base_url, asked = endpoint
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    model, settings = model_from_config(model_node("llm=api", "model_name=chosen-model"))
    assert settings["base_url"] == base_url
    asyncio.run(model.ainvoke([HumanMessage("hi")]))
    assert asked[-1][0] == "/v1/chat/completions"


def test_an_endpoint_on_the_launch_line_beats_the_environment(endpoint, monkeypatch):
    base_url, asked = endpoint
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    model, _ = model_from_config(
        model_node(
            "llm=api", "model_name=chosen-model", f"llm_base_url={base_url}/override"
        )
    )
    asyncio.run(model.ainvoke([HumanMessage("hi")]))
    assert asked[-1][0] == "/v1/override/chat/completions"


def test_with_neither_the_default_reaches_nothing(endpoint):
    """No provider's endpoint is a default of the preset: with neither the environment
    nor the launch line, the address is a dead loopback one.
    """
    from urllib.parse import urlsplit

    _, asked = endpoint
    _, settings = model_from_config(model_node("llm=api", "model_name=chosen-model"))
    assert settings["base_url"] == DEAD_ENDPOINT
    assert urlsplit(settings["base_url"]).hostname == "127.0.0.1"
    assert asked == []  # nothing was sent anywhere


def test_without_credentials_the_failure_says_which_and_where(endpoint, monkeypatch):
    _, asked = endpoint
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY and OPENAI_BASE_URL") as caught:
        model_from_config(model_node("llm=api", "model_name=chosen-model"))
    assert "OPENAI_API_KEY" in str(caught.value.__cause__)
    assert asked == []
