#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""probe_llm.py — will the saved mutation LLM carry a launch? Prints a verdict, never the key.

  reach   does the endpoint answer the saved key and model at all?
  all     reach; how many requests the key serves at once; and does the engine's own mutation
          request on a problem's baseline come back as a program that parses?

The third question is asked the way the engine asks it: the runtime's mutation prompt filled
with the problem's task text, metric list and baseline code, the request body of the
``llm=api`` preset (thinking enabled, the reasoning effort), its ``json_schema`` wire (a
strict JSON-schema response format; ``--structured-output-method`` names another) and the
router's own parse path. A request that fails here fails in the run.

scripts/probe_llm.sh fills the arguments from the settings saved for the skill. The key is
read from OPENAI_API_KEY and is not printed.

Exit status: 0 the launch may go, 1 it may not (the last lines say why), 2 the probe could
not run.
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time

KEY = os.environ.get("OPENAI_API_KEY", "")

SMALL_PROMPT = "Write the integers from 1 to 3000, one per line, with no other text."
BUDGET_PROMPT = "Reply with the numbers 1 to 60, comma-separated, and nothing else."  # longer than 16 tokens unanswered
BUDGET_OVERRIDE = "'+llm.models.0.extra_body.max_tokens=<n>'"
LADDER_START_TOKENS = 500
LADDER_MAX_TOKENS = 4000
PARALLEL_MAX_RATIO = 1.5  # a request that waited behind another takes at least this times longer


_REPORT = "probe_llm.report"


def say(text: str = "") -> None:
    """One line of the report on stdout; the key never appears, whatever an error message carried.

    The report is written through the logging module, as a record that carries the line and nothing else.
    """
    report = logging.getLogger(_REPORT)
    report.setLevel(logging.INFO)   # on its own: the root logger's level would drop the report
    report.handlers.clear()
    report.propagate = False
    report.addHandler(logging.StreamHandler(sys.stdout))
    report.info("%s", text.replace(KEY, "<key>") if KEY else text)


def describe(exc: BaseException) -> str:
    """One line: the HTTP status and the endpoint's own message, whatever the exception class.
    """
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
        if isinstance(body, dict):
            body = body.get("message") or body.get("code") or body
    text = " ".join(str(body or exc).split())
    if status is not None:
        return f"HTTP {status}: {text[:160]}"
    return f"{type(exc).__name__}: {text[:160]}"


def classify(exc: BaseException) -> str:
    return "refused" if getattr(exc, "status_code", None) == 429 else "error"


def small_model(args, max_tokens: int):
    """A client for the probe's own small requests. Their budget goes under both its names — the one
    the runtime's library sends (`max_completion_tokens`) and the one some endpoints read (`max_tokens`)
    — unless the endpoint has refused the second (reach() finds out).
    """
    from langchain_openai import ChatOpenAI

    extra = {} if getattr(args, "no_budget_name", False) else {"max_tokens": max_tokens}
    return ChatOpenAI(
        model=args.model,
        api_key=KEY,
        temperature=args.temperature,
        max_tokens=max_tokens,
        base_url=args.base_url,
        request_timeout=args.small_timeout,
        max_retries=0,  # a refusal is the measurement here: it must not be retried away
        extra_body=extra,
    )


def one_small(chat, index: int):
    start = time.time()
    try:
        chat.invoke(f"{SMALL_PROMPT} (request {index})")
    except Exception as exc:  # noqa: BLE001 - the probe reports what came back
        return classify(exc), time.time() - start, describe(exc)
    return "ok", time.time() - start, ""


def fire(chat, count: int):
    with ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(lambda i: one_small(chat, i), range(count)))


def reach(args) -> bool:
    say("1. Reachability — one small request with the saved key and model")
    kind, seconds, detail = fire(small_model(args, 16), 1)[0]
    if kind == "error" and "HTTP 400" in detail and "max_tokens" in detail:
        # this endpoint does not take the budget under its older name: the library's own name only
        args.no_budget_name = True
        kind, seconds, detail = fire(small_model(args, 16), 1)[0]
    if kind != "ok":
        say(f"   no answer ({seconds:.1f} s): {detail}")
        return False
    say(f"   answered in {seconds:.1f} s")
    return True


def budget(args) -> str:
    """Is the completion budget honoured under the name the runtime's library sends it?
    """
    from langchain_openai import ChatOpenAI

    say("   the completion budget, as the launch line sends it:")
    # the engine's client, built as the preset builds it: the budget goes in as max_tokens and
    # the library puts it on the wire as max_completion_tokens
    chat = ChatOpenAI(
        model=args.model,
        api_key=KEY,
        temperature=args.temperature,
        max_tokens=16,
        base_url=args.base_url,
        request_timeout=args.small_timeout,
        max_retries=0,
    )
    try:
        answer = chat.invoke(BUDGET_PROMPT)
    except Exception as exc:  # noqa: BLE001 - the probe reports what came back
        say(f"      could not tell: {describe(exc)}")
        return "unknown"
    made = _facts(answer)["completion"]
    if made is None:
        say("      could not tell: the answer carries no token count")
        return "unknown"
    if made <= 32:
        say(f"      honoured (16 asked, {made} made)")
        return "honoured"
    say(
        "      IGNORED under the name the runtime's library sends it, `max_completion_tokens`:"
        f" 16 asked, {made} made"
    )
    say("      the launch line's `max_tokens=<n>` caps nothing on this endpoint: a generation ends")
    say("      where the model ends it, and `request_timeout` is what bounds it. To enforce the budget, send")
    say(f"      it under the name this endpoint reads as well — llm_args+=({BUDGET_OVERRIDE}) — knowing")
    say("      the cap bounds the reasoning too: a call that needs more returns nothing (SKILL.md Step 5b)")
    return "ignored"


def _alone(args, tokens: int):
    """(seconds, detail) of one request of this size: the shortest of three, without a slow start.
    """
    chat, best, detail = small_model(args, tokens), float("inf"), ""
    for _ in range(3):
        kind, seconds, detail = fire(chat, 1)[0]
        if kind != "ok":
            return None, detail
        best = min(best, seconds)
    return best, ""


def concurrency(args, cap: int):
    """(the largest count the key answered side by side, whether a larger count failed); None = no ladder.
    """
    say("2. Concurrency — N small requests fired together, N stepped up to what the launch needs")
    # a request long enough to tell "served side by side" from "served one after the other":
    # its size is stepped up until one takes args.ladder_seconds alone
    tokens = LADDER_START_TOKENS
    alone, detail = _alone(args, tokens)
    for _ in range(3):
        if alone is None or alone >= 0.7 * args.ladder_seconds or tokens >= LADDER_MAX_TOKENS:
            break
        tokens = min(LADDER_MAX_TOKENS, int(tokens * args.ladder_seconds / max(alone, 0.05)))
        alone, detail = _alone(args, tokens)
    if alone is None:
        say(f"   one request alone failed: {detail}")
        return None
    say(f"   one request alone: {alone:.1f} s  ({tokens} completion tokens)")
    chat = small_model(args, tokens)
    served, count = 0, 2
    while count <= cap:
        rows = fire(chat, count)
        answered = [row[1] for row in rows if row[0] == "ok"]
        refused = [row for row in rows if row[0] == "refused"]
        failed = [row for row in rows if row[0] == "error"]
        middle = sorted(answered)[len(answered) // 2] if answered else float("inf")
        note = ""
        if len(answered) == count and middle > alone * PARALLEL_MAX_RATIO:
            # served k at a time, in waves: the mean elapsed is (waves + 1) / 2 times one request's
            mean = sum(answered) / len(answered)
            served = max(1, round(count / max(1.0, 2 * mean / alone - 1)))
            note = f"   <- served about {served} at a time; the rest waited"
        elif len(answered) < count:
            note = "   <- the limit is here"
        say(
            f"   {count:>2} together: {max(answered) if answered else 0:5.1f} s"
            f"   {len(answered)} answered, {len(refused)} refused (HTTP 429), {len(failed)} failed{note}"
        )
        for row in (refused + failed)[:2]:
            say(f"        {row[2]}")
        if note:
            return served, True
        served = count
        count += 2
    return served, False


def _provider_reader(chat) -> list:
    """Every `provider` the answers carry, in the order they arrive: behind a router it names the
    deployment that answered, and the message the library builds drops it. The clients of one
    process share one HTTP client, so the list is the probe's as a whole — a request cannot say
    which answer is its own, only which deployments answered.
    """
    seen = []
    hooks = getattr(getattr(getattr(chat, "root_client", None), "_client", None), "event_hooks", None)
    if isinstance(hooks, dict):

        def read(response):
            try:
                response.read()  # the hook runs before the body is read; reading it here caches it for the caller
                seen.append(response.json().get("provider"))
            except Exception:  # noqa: BLE001 - a body that is not JSON names no provider
                seen.append(None)

        hooks.setdefault("response", []).append(read)
    return seen


def _capture_class():
    from langchain_core.callbacks import BaseCallbackHandler

    class Capture(BaseCallbackHandler):
        """Sees the raw answer message of a call made through the router.
        """

        def __init__(self):
            super().__init__()
            self.message = None

        def on_llm_end(self, response, **kwargs):
            generations = getattr(response, "generations", None)
            if generations and generations[0]:
                self.message = getattr(generations[0][0], "message", None)

    return Capture


def _facts(message):
    """What the raw answer says about itself: finish reason, tokens, who answered.
    """
    meta = getattr(message, "response_metadata", None) or {}
    usage = getattr(message, "usage_metadata", None) or {}
    wire = meta.get("token_usage") or {}
    return {
        "finish": meta.get("finish_reason"),
        "completion": usage.get("output_tokens") or wire.get("completion_tokens"),
        "reasoning": (usage.get("output_token_details") or {}).get("reasoning")
        or (wire.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "provider": meta.get("provider"),
        "tool_call": bool(getattr(message, "tool_calls", None)),
    }


def _measured(text: str) -> dict:
    """The baseline's metrics as the gate wrote them (its `BASELINE OK: {...}` line) or as one JSON object.
    """
    if text.lstrip().startswith("{"):
        return json.loads(text)
    for line in text.splitlines():
        if line.startswith("BASELINE OK:"):
            return ast.literal_eval(line.split(":", 1)[1].strip())
    raise ValueError("no metrics in it: expected one JSON object or the gate's `BASELINE OK: {...}` line")


def _judge(parsed) -> str:
    """'' when the answer is a program that parses; otherwise what is wrong with it.
    """
    code = (getattr(parsed, "code", "") or "").strip()
    if not code:
        return "no code in the answer"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"the code does not parse (line {exc.lineno}: {exc.msg})"
    return ""


def _baseline_metrics(args, specs: dict) -> dict:
    """The metrics handed over with --metrics that the problem also names; none without --metrics.

    Raises ValueError when what was handed over is not the baseline's metrics.
    """
    if not args.metrics:
        return {}
    given = _measured(args.metrics)
    if not isinstance(given, dict):
        raise ValueError("not a mapping")
    return {key: float(value) for key, value in given.items() if key in specs}


def _mutation_messages(problem: Path, prompts: Path, formatter, measured: dict) -> list:
    """The engine's request for one parent of the problem, as the router is given it.

    A metric the gate did not hand over is shown as its sentinel, as the engine shows a missing one.
    """
    metrics = {
        key: measured.get(key, formatter.context.specs[key].sentinel_value)
        for key in formatter.context.prompt_keys()
    }
    block = (
        f"=== Parent 1 ===\n```python\n{(problem / 'initial_programs' / 'baseline.py').read_text()}\n```\n\n"
        f"## Program Metrics\n\n{formatter.format_metrics_block(metrics)}\n"
    )
    system = (prompts / "system.txt").read_text().format(
        task_description=(problem / "task_description.txt").read_text(),
        metrics_description=formatter.format_metrics_description(),
    )
    user = (prompts / "user.txt").read_text().format(count=1, parent_blocks=block)
    return [("system", system), ("human", user)]


def _say_request(args, messages: list, measured: dict) -> None:
    """The report's heading of the mutation request: what is sent, with which settings.
    """
    system, user = (text for _, text in messages)
    say()
    say(f"3. Mutation request — the engine's own prompt, schema and request body, {args.calls} times")
    say(
        f"   system {len(system)} chars, user {len(user)} chars;"
        f" model={args.model} effort={args.effort} max_tokens={args.max_tokens}"
        f" answer_format={args.structured_output_method}"
    )
    if measured:
        shown = ", ".join(
            f"{key} {measured[key]:g}" for key in ("device_span_us", "fitness") if key in measured
        )
        say(f"   baseline in the block: {shown or ', '.join(measured)}")
    else:
        say("   (no measured baseline handed over: the metrics in the block are the sentinels)")


def _one_call(bound, messages: list, capture_class, gate, index: int):
    """(index, seconds, the parsed answer or None, '' or the error, the raw message or None) of one request.
    """
    with gate:
        capture = capture_class()
        start = time.time()
        try:
            parsed = bound.invoke(messages, config={"callbacks": [capture]})
        except Exception as exc:  # noqa: BLE001 - the probe reports what came back
            return index, time.time() - start, None, describe(exc), capture.message
        return index, time.time() - start, parsed, "", capture.message


def _say_call(index: int, seconds: float, parsed, error: str, message):
    """One line of the report for one request; the row the verdict is read from.
    """
    facts = _facts(message) if message is not None else {}
    wrong = f"FAILED: {error}" if error else _judge(parsed)
    how = "-" if error else ("tool call" if facts.get("tool_call") else "JSON text")
    size = len((getattr(parsed, "code", "") or "").strip())
    note = wrong or f"code parses ({size} chars)"
    say(
        f"   {index}  {seconds:5.0f} s   finish={facts.get('finish', '?')}"
        f"   reasoning {facts.get('reasoning') or 0:,} / completion {facts.get('completion') or 0:,} tokens"
        f"   {how}   {'schema OK' if parsed is not None else 'no schema'}"
        f"   {note}"
    )
    return wrong, parsed, facts


def mutation(args, problem: Path, side_by_side: int):
    """The engine's mutation request, args.calls times: per call what was wrong, the answer, the facts.

    (None, None) when the arguments do not make a request (the report says which).
    """
    from loguru import logger
    import yaml

    logger.disable("gigaevo")  # the probe prints its own lines
    from langchain_openai import ChatOpenAI

    import gigaevo  # noqa: E402 - after the log is quiet
    from gigaevo.llm.agents.mutation import MutationStructuredOutput
    from gigaevo.llm.models import MultiModelRouter
    from gigaevo.programs.metrics.context import MetricsContext
    from gigaevo.programs.metrics.formatter import MetricsFormatter

    specs = (yaml.safe_load((problem / "metrics.yaml").read_text()) or {}).get("specs") or {}
    formatter = MetricsFormatter(MetricsContext.from_dict(specs=specs))
    try:
        measured = _baseline_metrics(args, specs)
    except (ValueError, SyntaxError) as exc:
        say(f"cannot probe: --metrics is not the baseline's metrics ({exc})")
        return None, None
    prompts = Path(gigaevo.__file__).parent / "prompts" / "mutation"
    messages = _mutation_messages(problem, prompts, formatter, measured)
    _say_request(args, messages, measured)

    def client():
        """The engine's client and router, and the bound call of one request.
        """
        chat = ChatOpenAI(
            model=args.model,
            api_key=KEY,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            base_url=args.base_url,
            request_timeout=args.request_timeout,
            max_retries=2,  # the preset's value
            extra_body={"thinking": {"type": "enabled"}, "reasoning_effort": args.effort},
        )
        # as in the run: the router's construction asks the endpoint for GET <base_url>/models
        router = MultiModelRouter(
            [chat], [1.0], name="mutation", structured_output_method=args.structured_output_method
        )
        return chat, router.with_structured_output(MutationStructuredOutput)

    try:
        chat, bound = client()  # once here, so that a refused endpoint is said once, before any call is made
    except RuntimeError as exc:  # the startup check's own words: which URL, what status
        say(f"   the engine's startup check failed: {' '.join(str(exc).split())[:300]}")
        return [], []
    answered_by = _provider_reader(chat)
    # at most side_by_side requests on the endpoint at once
    gate = threading.Semaphore(max(1, min(args.calls, side_by_side)))
    one = partial(_one_call, bound, messages, _capture_class(), gate)
    results = []
    with ThreadPoolExecutor(max_workers=args.calls) as pool:
        for answer in pool.map(one, range(1, args.calls + 1)):
            results.append(_say_call(*answer))
    return results, [name for name in answered_by if name]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="probe_llm.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="what", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-url", required=True, help="the endpoint base URL the key is valid for")
    common.add_argument("--model", required=True, help="the model code the endpoint knows")
    common.add_argument("--temperature", type=float, default=0.6, help="the engine's default")
    common.add_argument("--small-timeout", type=float, default=120.0, help="seconds one small request may take")
    commands.add_parser("reach", parents=[common], help="does the endpoint answer at all")
    everything = commands.add_parser("all", parents=[common], help="reach, concurrency, mutation request")
    everything.add_argument("--effort", required=True, help="the reasoning effort the launch will use")
    everything.add_argument("--max-tokens", type=int, required=True, help="the completion budget the launch will use")
    everything.add_argument("--problem-dir", required=True, help="problems/<NAME> of the runtime")
    everything.add_argument("--mode", choices=("engine", "guided"), default="engine")
    everything.add_argument("--fanout", type=int, default=0, help="engine: max_in_flight of the launch")
    everything.add_argument("--calls", type=int, default=3, help="mutation requests to send (2 must answer)")
    everything.add_argument("--metrics", help="the baseline's measured metrics, one JSON object")
    everything.add_argument("--request-timeout", type=float, default=1200.0, help="the launch line's request_timeout")
    everything.add_argument(
        "--structured-output-method",
        default="json_schema",  # the llm=api preset's value
        choices=("json_schema", "function_calling", "json_mode", "auto"),
        help="how the shape of an answer is asked for: the preset's value, or the launch line's override",
    )
    everything.add_argument("--ladder-seconds", type=float, default=5.0, help="how long one ladder request takes alone")
    return parser.parse_args(argv)


def _cannot_run(args) -> str:
    """Why the probe cannot run with these arguments, in the report's words; '' when it can.
    """
    if not KEY:
        return "cannot probe: OPENAI_API_KEY is not set"
    if args.what == "all" and not (Path(args.problem_dir) / "metrics.yaml").is_file():
        return f"cannot probe: {args.problem_dir} is not a problem directory (no metrics.yaml)"
    if getattr(args, "fanout", 0) < 0 or getattr(args, "calls", 3) < 1:
        return "cannot probe: --fanout must be 0 or more and --calls 1 or more"
    return ""


def _say_settings(args) -> None:
    """The report's heading: the settings a launch would use, the key masked.
    """
    masked = f"{KEY[:5]}…{KEY[-3:]}" if len(KEY) >= 12 else "****"
    say("LLM PROBE — the settings a launch would use")
    say(f"   model       : {args.model}")
    say(f"   effort      : {getattr(args, 'effort', '-')}")
    say(f"   max tokens  : {getattr(args, 'max_tokens', '-')}")
    say(f"   endpoint    : {args.base_url}")
    say(f"   key         : {masked}  (masked)")
    say(f"   mode        : {getattr(args, 'mode', '-')}")
    say(
        f"   fan-out     : {getattr(args, 'fanout', '-')}   "
        "(the engine keeps max_in_flight + 2 requests on the endpoint)"
    )
    say()


def _say_limit(args, served: int, limited: bool, needed: int) -> int | None:
    """Says what the concurrency ladder means for the launch.

    Gives the fan-out the report ends with; None when the key serves one request at a time and the engine
    keeps three on it.
    """
    if args.mode != "engine":
        if served == 0:
            say("   the key refuses a second request: the search is sequential and fits")
        return args.fanout
    if served == 0:
        say()
        say(
            "LLM PROBE FAILED — this key refuses a second request, and the engine keeps three on it even at"
            " the smallest fan-out: a mutation call, and the insights and lineage calls of the program being"
            " measured, the last two side by side"
        )
        return None
    cap = max(4, needed + 2)
    fanout = min(args.fanout, max(1, served - 2)) if limited else args.fanout
    if not limited:
        say(f"   no limit found up to {cap}: the launch's {needed} requests fit")
    elif served >= needed:
        say(f"   the key answered {served} side by side and no more: the launch's {needed} requests fit")
    elif served >= 3:
        say(
            f"   the key answered {served} side by side, fewer than the {needed} the launch keeps on it:"
            f" MAX_IN_FLIGHT={fanout}"
        )
    else:
        say(
            f"   the key serves {served} request{'s' if served > 1 else ''} at a time, and the engine keeps 3"
            " on it at the smallest fan-out: MAX_IN_FLIGHT=1, with those calls queuing behind each other —"
            " a queueing pair must both fit the stage's stage_timeout"
        )
    return fanout


def _say_mutation_verdict(results: list) -> bool:
    """Says whether enough mutation requests returned a program that parses; False when they did not.
    """
    good = [row for row in results if not row[0]]
    say()
    if len(good) < min(len(results), 2):
        say(f"LLM PROBE FAILED — {len(good)} of {len(results)} mutation requests returned a program that parses")
        for wrong, _, _ in results:
            if wrong:
                say(f"   {wrong}")
        say(
            "   an HTTP 504 or a timeout: a server-side generation cap — lower max_tokens below it"
            " (Step 5a); finish=length with no code: the thinking ate the budget — raise max_tokens"
            " within that cap or lower the effort; a code that does not parse, or a 4xx: this model"
            " or endpoint does not carry the request — do not launch"
        )
        return False
    say(f"LLM PROBE OK — {len(good)} of {len(results)} mutation requests returned a program that parses")
    return True


def _say_answered_by(answered_by: list) -> None:
    """Says which deployments answered, and when one model code hid several, that the run should pin one.
    """
    if not answered_by:
        return
    counted = sorted({name: answered_by.count(name) for name in answered_by}.items())
    say("   answered by: " + ", ".join(f"{name} ({count})" for name, count in counted))
    if len(counted) > 1:
        say(
            "   … different deployments behind one model code answered these requests: pin one for the run"
            " (SKILL.md Step 0.5a)"
        )


def _say_reached(args) -> bool:
    """Says whether the endpoint answered the probe's first small request.
    """
    answered = reach(args)
    if not answered:
        say()
        say(
            "LLM PROBE FAILED — the endpoint did not answer: the key, the model code, the endpoint"
            " URL or the network (SKILL.md Step 5a)"
        )
    return answered


def _say_concurrency(args):
    """Says the concurrency ladder and what it means for the launch.

    Gives how many requests the key answered side by side with the fan-out the report ends with; None
    when the probe fails here.
    """
    needed = args.fanout + 2 if args.mode == "engine" else 2
    ladder = concurrency(args, max(4, needed + 2))
    say()
    if ladder is None:
        say("LLM PROBE FAILED — a request the endpoint answered alone failed when it was repeated")
        return None
    served, limited = ladder
    fanout = _say_limit(args, served, limited, needed)
    if fanout is None:
        return None
    return served, fanout


def _say_mutation(args, served: int, fanout: int, capped: str) -> int:
    """Says the verdict on the engine's own mutation request; the probe's exit status.
    """
    results, answered_by = mutation(args, Path(args.problem_dir), served)
    if results is None:
        return 2
    if not results:
        say()
        say("LLM PROBE FAILED — the engine's own startup check refused this endpoint: do not launch")
        return 1
    if not _say_mutation_verdict(results):
        return 1
    if capped == "ignored":
        say("   the completion budget is not enforced on this endpoint as the launch line sends it: see section 1")
    _say_answered_by(answered_by)
    if args.mode == "engine":
        say(f"MAX_IN_FLIGHT={fanout}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    problem = _cannot_run(args)
    if problem:
        say(problem)
        return 2
    _say_settings(args)
    if not _say_reached(args):
        return 1
    if args.what == "reach":
        say()
        say("LLM PROBE OK — the endpoint answered")
        return 0
    capped = budget(args)
    say()
    verdict = _say_concurrency(args)
    if verdict is None:
        return 1
    return _say_mutation(args, *verdict, capped)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
