# ruff: noqa
"""
title: MLflow Filter Pipeline
author: open-webui
date: 2026-04-20
version: 0.0.9
license: MIT
description: A filter pipeline that uses MLflow for tracing multi-turn chat sessions, including tool/MCP calls with per-span timing and per-trace token usage.
requirements: mlflow>=3.0.0
"""

from typing import List, Optional, Tuple, Any
import os
import re
import json
import time
import uuid
import contextlib

from utils.pipelines.main import get_last_user_message
from pydantic import BaseModel
import mlflow
from mlflow import MlflowClient
from mlflow.entities import SpanType
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey


def extract_latest_user_input(text: str) -> str:
    """If text contains a <chat_history> block, return only the last USER: segment inside it."""
    match = re.search(r"<chat_history>(.*?)</chat_history>", text, re.DOTALL)
    if match:
        history = match.group(1)
        user_messages = re.findall(r"USER:\s*(.*?)(?=\s*ASSISTANT:|\s*$)", history, re.DOTALL)
        if user_messages:
            return user_messages[-1].strip()
    return text


def get_last_assistant_message_obj(messages: List[dict]) -> dict:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message
    return {}


def _current_turn_messages(messages: List[dict]) -> List[dict]:
    """
    Return only the messages that belong to the CURRENT turn.

    `body["messages"]` is the full conversation history; every prior assistant
    message still carries its own tool-call `output`. Scanning the whole history
    would re-log earlier turns on every request. The current turn is everything
    from the last user message onward.
    """
    last_user_idx = -1
    for i, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            last_user_idx = i
    if last_user_idx == -1:
        return messages
    return messages[last_user_idx:]


def extract_assistant_parts(messages: List[dict]) -> Tuple[str, str]:
    """
    Returns (answer_text, reasoning_text) from the latest assistant message.
    Handles plain string content, structured `output` arrays (reasoning models),
    and list-of-parts content. Tool-call plumbing is skipped here.
    """
    answer_parts: List[str] = []
    reasoning_parts: List[str] = []

    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue

        content = message.get("content")
        if isinstance(content, str) and content.strip():
            answer_parts.append(content.strip())

        output = message.get("output")
        if isinstance(output, list):
            for part in output:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("function_call", "function_call_output"):
                    continue
                subtexts = [
                    sub.get("text", "")
                    for sub in part.get("content", [])
                    if isinstance(sub, dict) and sub.get("text")
                ]
                if ptype == "reasoning":
                    reasoning_parts.extend(subtexts)
                else:
                    answer_parts.extend(subtexts)

        elif isinstance(content, list):
            for p in content:
                if isinstance(p, dict):
                    text = p.get("text") or p.get("content") or ""
                    if text:
                        answer_parts.append(text)

        break

    return "".join(answer_parts).strip(), "".join(reasoning_parts).strip()


def _coerce_json(value: Any) -> Any:
    """Best-effort: turn a JSON string into a dict/list; otherwise return as-is."""
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        s = value.strip()
        if s and s[0] in "{[":
            try:
                return json.loads(s)
            except (json.JSONDecodeError, ValueError):
                return value
    return value


def _flatten_responses_output(output_field: Any) -> Any:
    """Concatenate text parts of a function_call_output and JSON-decode if possible."""
    if isinstance(output_field, list):
        texts = [
            part.get("text", "")
            for part in output_field
            if isinstance(part, dict) and part.get("text")
        ]
        if texts:
            return _coerce_json("".join(texts))
    return _coerce_json(output_field)


def _extract_duration_ns(obj: Any) -> Optional[int]:
    """
    Best-effort extraction of a per-item duration in nanoseconds.

    Recognizes several conventions:
      - Ollama-style *_duration keys (already ns).
      - generic `duration_ns`.
      - seconds-based `duration` / `latency` / `elapsed` (converted to ns).
      - millisecond-based `duration_ms` / `latency_ms` (converted to ns).
    Returns None when nothing usable is present.
    """
    if not isinstance(obj, dict):
        return None
    # Native nanosecond fields.
    for key in ("total_duration", "duration_ns"):
        v = obj.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return int(v)
    # Millisecond fields.
    for key in ("duration_ms", "latency_ms", "elapsed_ms"):
        v = obj.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return int(v * 1e6)
    # Second fields.
    for key in ("duration", "latency", "elapsed"):
        v = obj.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return int(v * 1e9)
    return None


def _parse_responses_output(output: list) -> List[dict]:
    """Parse an OpenAI Responses-API `output` array into normalized tool calls."""
    results_by_call: dict = {}
    duration_by_call: dict = {}
    for part in output:
        if isinstance(part, dict) and part.get("type") == "function_call_output":
            cid = part.get("call_id") or part.get("id")
            results_by_call[cid] = _flatten_responses_output(part.get("output"))
            dur = _extract_duration_ns(part)
            if dur:
                duration_by_call[cid] = dur

    calls: List[dict] = []
    for part in output:
        if not isinstance(part, dict) or part.get("type") != "function_call":
            continue
        name = part.get("name")
        if not name:
            continue
        cid = part.get("call_id") or part.get("id")
        calls.append({
            "id": cid,
            "name": name,
            "arguments": _coerce_json(part.get("arguments")),
            "result": results_by_call.get(cid),
            "status": part.get("status"),
            "duration_ns": _extract_duration_ns(part) or duration_by_call.get(cid),
        })
    return calls


def _normalize_tool_call(raw: dict, results_by_id: dict, index: int) -> Optional[dict]:
    """Generic fallback normalizer for non-Responses-API tool-call shapes."""
    if not isinstance(raw, dict):
        return None
    fn = raw.get("function") if isinstance(raw.get("function"), dict) else raw
    name = fn.get("name") or raw.get("name") or raw.get("tool_name") or raw.get("tool")
    if not name:
        return None
    tc_id = raw.get("id") or raw.get("tool_call_id") or raw.get("call_id") or f"{name}-{index}"
    args = _coerce_json(
        fn.get("arguments")
        if fn.get("arguments") is not None
        else (raw.get("arguments") if raw.get("arguments") is not None else raw.get("parameters"))
    )
    result = results_by_id.get(tc_id)
    if result is None:
        result = _coerce_json(
            raw.get("result") or raw.get("output") or raw.get("response")
            or raw.get("content") or raw.get("document")
        )
    return {
        "id": tc_id,
        "name": name,
        "arguments": args,
        "result": result,
        "status": None,
        "duration_ns": _extract_duration_ns(raw),
    }


def extract_tool_calls(messages: List[dict]) -> List[dict]:
    """
    Return a normalized list of tool invocations for the CURRENT turn only:
        [{"id", "name", "arguments", "result", "status", "duration_ns"}, ...]
    Scoped to the current turn; reads the Responses-API `output` from the latest
    assistant message first, then generic fallbacks.
    """
    normalized: List[dict] = []
    seen: set = set()

    def _dedupe_add(nc: Optional[dict]):
        if nc is None:
            return
        key = (
            nc.get("id"),
            nc["name"],
            json.dumps(nc["arguments"], sort_keys=True, default=str),
        )
        if key in seen:
            return
        seen.add(key)
        normalized.append(nc)

    turn = _current_turn_messages(messages)

    # 1. Responses-API output on the latest assistant message.
    last_assistant: Optional[dict] = None
    for m in reversed(turn):
        if isinstance(m, dict) and m.get("role") == "assistant":
            last_assistant = m
            break
    if last_assistant is None:
        for m in reversed(turn):
            if isinstance(m, dict) and isinstance(m.get("output"), list):
                last_assistant = m
                break

    if last_assistant is not None and isinstance(last_assistant.get("output"), list):
        for nc in _parse_responses_output(last_assistant["output"]):
            _dedupe_add(nc)

    # 2. Generic fallbacks (current turn only).
    results_by_id: dict = {}
    for m in turn:
        if isinstance(m, dict) and m.get("role") == "tool":
            tc_id = m.get("tool_call_id") or m.get("id") or m.get("name")
            results_by_id[tc_id] = _coerce_json(m.get("content"))

    raw_calls: List[dict] = []
    for m in turn:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            raw_calls.append(tc)
        if m.get("role") == "assistant":
            for src in m.get("sources") or []:
                if isinstance(src, dict):
                    raw_calls.append(src)
            for tr in m.get("tool_responses") or []:
                if isinstance(tr, dict):
                    raw_calls.append(tr)

    for i, raw in enumerate(raw_calls):
        _dedupe_add(_normalize_tool_call(raw, results_by_id, i))

    return normalized


def _first_int(source: dict, keys: Tuple[str, ...]) -> Optional[int]:
    """Return the first present, positive-or-zero integer among `keys` in `source`."""
    for k in keys:
        v = source.get(k)
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and v >= 0:
            return int(v)
        if isinstance(v, str) and v.isdigit():
            return int(v)
    return None


def _usage_candidates(assistant_obj: dict, body: dict) -> List[dict]:
    """
    Every place Open WebUI / different backends may stash usage numbers, in
    priority order. vLLM (OpenAI-style) usually lands in `info.usage`; Ollama
    puts counts directly in `info`.
    """
    candidates: List[Any] = []
    if isinstance(assistant_obj, dict):
        candidates.append(assistant_obj.get("usage"))
        info = assistant_obj.get("info")
        if isinstance(info, dict):
            candidates.append(info.get("usage"))
            candidates.append(info)
        candidates.append(assistant_obj)
    if isinstance(body, dict):
        candidates.append(body.get("usage"))
        info = body.get("info")
        if isinstance(info, dict):
            candidates.append(info.get("usage"))
            candidates.append(info)
    return [c for c in candidates if isinstance(c, dict)]


def _extract_token_usage(assistant_obj: dict, body: dict) -> dict:
    """
    Return a normalized token-usage dict keyed by MLflow's TokenUsageKey,
    accepting both OpenAI-style (prompt_tokens/completion_tokens/total_tokens)
    and Ollama-style (prompt_eval_count/eval_count) field names. Empty dict if
    nothing usable is found.
    """
    input_keys = ("prompt_tokens", "input_tokens", "prompt_eval_count")
    output_keys = ("completion_tokens", "output_tokens", "eval_count")
    total_keys = ("total_tokens",)

    for src in _usage_candidates(assistant_obj, body):
        input_tokens = _first_int(src, input_keys)
        output_tokens = _first_int(src, output_keys)
        total_tokens = _first_int(src, total_keys)

        if input_tokens is None and output_tokens is None and total_tokens is None:
            continue

        usage: dict = {}
        if input_tokens is not None:
            usage[TokenUsageKey.INPUT_TOKENS] = input_tokens
        if output_tokens is not None:
            usage[TokenUsageKey.OUTPUT_TOKENS] = output_tokens
        if total_tokens is not None:
            usage[TokenUsageKey.TOTAL_TOKENS] = total_tokens
        elif input_tokens is not None and output_tokens is not None:
            usage[TokenUsageKey.TOTAL_TOKENS] = input_tokens + output_tokens
        return usage

    return {}


def _llm_duration_ns(assistant_obj: dict, body: dict) -> Optional[int]:
    """
    Extract real LLM generation time in ns if the backend reports it.
    Ollama returns `total_duration`; otherwise sum the phase durations.
    """
    for info in _usage_candidates(assistant_obj, body):
        total = info.get("total_duration")
        if isinstance(total, (int, float)) and total > 0:
            return int(total)
        phases = [
            info.get("prompt_eval_duration"),
            info.get("eval_duration"),
            info.get("load_duration"),
        ]
        phase_sum = sum(p for p in phases if isinstance(p, (int, float)) and p > 0)
        if phase_sum > 0:
            return int(phase_sum)
    return None


def allocate_span_timings(
    durations_ns: List[Optional[int]],
    start_ns: int,
    end_ns: int,
) -> Tuple[List[Tuple[int, int]], List[bool]]:
    """
    Lay out sequential (start, end) windows for a list of spans over [start_ns, end_ns].

    - Spans with a known duration keep it (measured).
    - Spans with duration None share the leftover time evenly (estimated).
    - Everything is packed back-to-back, anchored so the LAST span ends at end_ns.
      A known-total shorter than the window leaves a small leading gap, which
      naturally represents queue / prompt-processing latency before the first span.

    Returns (segments, estimated_flags) aligned with `durations_ns`.
    """
    n = len(durations_ns)
    if n == 0:
        return [], []

    window = max(end_ns - start_ns, 1)
    known_total = sum(d for d in durations_ns if d)
    unknown_count = sum(1 for d in durations_ns if not d)

    # Decide each span's resolved duration.
    if known_total >= window:
        # Measured durations don't fit (clock skew / overlap) -> even split.
        seg = window // n
        resolved = [seg] * n
        estimated_flags = [True] * n
    else:
        remaining = window - known_total
        fill = (remaining // unknown_count) if unknown_count else 0
        resolved, estimated_flags = [], []
        for d in durations_ns:
            if d:
                resolved.append(d)
                estimated_flags.append(False)
            else:
                resolved.append(fill)
                estimated_flags.append(True)

    # Pack back-to-back, anchored to the end.
    segments: List[Tuple[int, int]] = [(0, 0)] * n
    cursor = end_ns
    for i in range(n - 1, -1, -1):
        e = cursor
        s = max(e - resolved[i], start_ns)
        segments[i] = (s, e)
        cursor = s
    return segments, estimated_flags


class Pipeline:
    class Valves(BaseModel):
        pipelines: List[str] = []
        priority: int = 0
        mlflow_tracking_uri: str = "http://localhost:5000"
        mlflow_experiment_name: str = "open-webui"
        estimate_span_timing: bool = True
        debug: bool = False

    def __init__(self):
        self.type = "filter"
        self.name = "MLflow Filter"

        self.valves = self.Valves(**{
            "pipelines": ["*"],
            "mlflow_tracking_uri": os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
            "mlflow_experiment_name": os.getenv("MLFLOW_EXPERIMENT_NAME", "open-webui"),
            "estimate_span_timing": os.getenv("ESTIMATE_SPAN_TIMING", "true").lower() == "true",
            "debug": os.getenv("DEBUG_MODE", "false").lower() == "true",
        })

        self.pending_inlets: dict = {}
        self.client: Optional[MlflowClient] = None
        self.experiment_id: Optional[str] = None

    def log(self, message: str):
        if self.valves.debug:
            print(f"[DEBUG] {message}", flush=True)

    async def on_startup(self):
        self.log(f"on_startup triggered for {__name__}")
        self._setup_mlflow()

    async def on_shutdown(self):
        self.log(f"on_shutdown triggered for {__name__}")

    async def on_valves_updated(self):
        self.log("Valves updated, resetting MLflow config.")
        self._setup_mlflow()

    def _setup_mlflow(self):
        mlflow.set_tracking_uri(self.valves.mlflow_tracking_uri)
        experiment = mlflow.set_experiment(self.valves.mlflow_experiment_name)
        self.experiment_id = experiment.experiment_id
        self.client = MlflowClient(tracking_uri=self.valves.mlflow_tracking_uri)
        self.log(
            f"MLflow configured — uri: {self.valves.mlflow_tracking_uri}, "
            f"experiment: {self.valves.mlflow_experiment_name} ({self.experiment_id})"
        )

    def _trace_context(self, chat_id: str, user_email: str):
        try:
            return mlflow.tracing.context(session_id=chat_id, user=user_email)
        except (AttributeError, TypeError):
            return contextlib.nullcontext()

    async def inlet(self, body: dict, user: Optional[dict] = None) -> dict:
        self.log("MLflow Filter INLET called")

        metadata = body.get("metadata", {})
        chat_id = body.get("chat_id") or metadata.get("chat_id") or str(uuid.uuid4())

        if chat_id == "local":
            session_id = metadata.get("session_id") or str(uuid.uuid4())
            metadata["session_id"] = session_id
            chat_id = f"temporary-session-{session_id}"

        metadata["chat_id"] = chat_id
        body["metadata"] = metadata

        self.pending_inlets[chat_id] = {
            "chat_id": chat_id,
            "input": extract_latest_user_input(get_last_user_message(body["messages"])),
            "model": body.get("model"),
            "user_email": user.get("email") if user else None,
            "start_time_ns": time.time_ns(),
        }

        self.log(f"Stored inlet snapshot for chat_id: {chat_id}")
        return body

    async def outlet(self, body: dict, user: Optional[dict] = None) -> dict:
        self.log("MLflow Filter OUTLET called")

        end_time_ns = time.time_ns()

        chat_id = body.get("chat_id") or body.get("metadata", {}).get("chat_id")
        if not chat_id:
            self.log("[WARNING] No chat_id in outlet body — skipping trace")
            return body

        inlet_data = self.pending_inlets.pop(chat_id, None)
        if inlet_data is None:
            self.log(f"[WARNING] No inlet snapshot found for chat_id: {chat_id} — skipping trace")
            return body

        if self.client is None:
            self._setup_mlflow()

        user_email = inlet_data["user_email"] or (user.get("email") if user else "unknown")
        model = inlet_data["model"] or body.get("model", "unknown")
        user_input = inlet_data["input"]
        start_time_ns = inlet_data.get("start_time_ns", end_time_ns)

        assistant_message, reasoning = extract_assistant_parts(body["messages"])
        assistant_message_obj = get_last_assistant_message_obj(body["messages"])

        if self.valves.debug and assistant_message_obj:
            self.log(f"OUTLET assistant obj keys: {list(assistant_message_obj.keys())}")

        tool_calls = extract_tool_calls(body["messages"])

        # Token usage + real LLM duration (if the backend reports them).
        token_usage = _extract_token_usage(assistant_message_obj, body)
        llm_real_duration_ns = _llm_duration_ns(assistant_message_obj, body)

        if self.valves.debug:
            if token_usage:
                self.log(f"OUTLET token usage: {token_usage}")
            else:
                self.log("OUTLET token usage: none found in payload")

        # ---- Build the per-span timing layout ----
        # Order of children in the timeline: tools (in call order), then final LLM.
        if self.valves.estimate_span_timing:
            durations = [tc.get("duration_ns") for tc in tool_calls] + [llm_real_duration_ns]
            segments, estimated_flags = allocate_span_timings(durations, start_time_ns, end_time_ns)
            tool_segments = segments[:-1]
            tool_estimated = estimated_flags[:-1]
            llm_segment = segments[-1]
            llm_estimated = estimated_flags[-1]
        else:
            # Legacy behaviour: everything spans the full window.
            full = (start_time_ns, end_time_ns)
            tool_segments = [full] * len(tool_calls)
            tool_estimated = [True] * len(tool_calls)
            llm_segment = full
            llm_estimated = True

        if self.valves.debug:
            self.log(f"OUTLET detected {len(tool_calls)} tool call(s): "
                     f"{[tc['name'] for tc in tool_calls]}")
            for tc, (s, e), est in zip(tool_calls, tool_segments, tool_estimated):
                self.log(f"  - {tc['name']}: {(e - s) / 1e9:.3f}s "
                         f"({'estimated' if est else 'measured'})")
            self.log(f"  - llm: {(llm_segment[1] - llm_segment[0]) / 1e9:.3f}s "
                     f"({'estimated' if llm_estimated else 'measured'})")

        # OpenAI-compatible message so the Reasoning tab populates.
        message_obj = {"role": "assistant", "content": assistant_message}
        if reasoning:
            message_obj["reasoning"] = reasoning
        llm_outputs = {"choices": [{"message": message_obj}]}

        # Root/trace-level attributes (model always; usage for quick inspection).
        root_attributes = {SpanAttributeKey.MODEL: model}

        try:
            with self._trace_context(chat_id, user_email):
                root_span = self.client.start_trace(
                    name="chat_turn",
                    span_type=SpanType.AGENT,
                    inputs={"user": user_input},
                    tags={"owui_chat_id": chat_id},
                    experiment_id=self.experiment_id,
                    start_time_ns=start_time_ns,
                )
                trace_id = getattr(root_span, "trace_id", None) or root_span.request_id

                # One TOOL span per detected call, each with its own window.
                for tc, (s_ns, e_ns), est in zip(tool_calls, tool_segments, tool_estimated):
                    tool_attrs = {
                        "tool.name": tc["name"],
                        "tool.call_id": tc["id"],
                        "timing.estimated": est,
                    }
                    if tc.get("status"):
                        tool_attrs["tool.status"] = tc["status"]
                    tool_span = self.client.start_span(
                        name=f"tool: {tc['name']}",
                        trace_id=trace_id,
                        parent_id=root_span.span_id,
                        span_type=SpanType.TOOL,
                        inputs={"name": tc["name"], "arguments": tc["arguments"]},
                        start_time_ns=s_ns,
                    )
                    self.client.end_span(
                        trace_id=trace_id,
                        span_id=tool_span.span_id,
                        outputs={"result": tc["result"]},
                        attributes=tool_attrs,
                        end_time_ns=e_ns,
                    )

                # Final LLM span (answer generation) — carries the token usage
                # so MLflow aggregates it into the per-trace token usage widget.
                llm_span = self.client.start_span(
                    name="llm",
                    trace_id=trace_id,
                    parent_id=root_span.span_id,
                    span_type=SpanType.LLM,
                    inputs={"messages": [{"role": "user", "content": user_input}]},
                    start_time_ns=llm_segment[0],
                )
                llm_span_attributes = {
                    SpanAttributeKey.MODEL: model,
                    "timing.estimated": llm_estimated,
                }
                if token_usage:
                    # Primary key MLflow aggregates from.
                    llm_span_attributes[SpanAttributeKey.CHAT_USAGE] = token_usage
                    # Legacy per-span attributes for older UI readers.
                    if TokenUsageKey.INPUT_TOKENS in token_usage:
                        llm_span_attributes["llm.token_usage.input_tokens"] = \
                            token_usage[TokenUsageKey.INPUT_TOKENS]
                    if TokenUsageKey.OUTPUT_TOKENS in token_usage:
                        llm_span_attributes["llm.token_usage.output_tokens"] = \
                            token_usage[TokenUsageKey.OUTPUT_TOKENS]
                    if TokenUsageKey.TOTAL_TOKENS in token_usage:
                        llm_span_attributes["llm.token_usage.total_tokens"] = \
                            token_usage[TokenUsageKey.TOTAL_TOKENS]
                self.client.end_span(
                    trace_id=trace_id,
                    span_id=llm_span.span_id,
                    outputs=llm_outputs,
                    attributes=llm_span_attributes,
                    end_time_ns=llm_segment[1],
                )

                # NOTE: usage is intentionally NOT set on the root span — MLflow
                # aggregates usage across spans, so setting it here too would
                # double-count the trace total.
                self.client.end_trace(
                    trace_id=trace_id,
                    outputs={"response": assistant_message},
                    attributes=root_attributes,
                    end_time_ns=end_time_ns,
                )

            self.log(f"MLflow trace logged for chat_id: {chat_id} "
                     f"(trace_id: {trace_id}, tools: {len(tool_calls)}, "
                     f"tokens: {token_usage or 'n/a'})")
        except Exception as e:
            warning = f"[WARNING] Failed to log MLflow trace ({type(e).__name__}) for chat_id: {chat_id}: {e}"
            self.log(warning)

        return body
