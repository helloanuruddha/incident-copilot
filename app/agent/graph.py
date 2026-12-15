"""The incident agent: a LangGraph loop in which the model calls our tools, then one answer call.

    START -> guard --(router sure it is off-topic)--------------------------------> END (refused)
               |
               v
             agent <-------------------+      LLM with the tools attached (1 call per round)
               | tool calls?           |
               +-- yes --> tools ------+      run the calls; at most `max_steps` rounds
               |             | step limit reached
               v             v
             answer                              one structured call -> cited Answer
               |
               v
             check ----------------------> END   redact secrets; optional output judge

- guard, cheapest check first (app/guardrails/): prompt injection in the question -> refused
  (regex, no model call); then the Phase 2 semantic router: confident off-topic -> refused, no
  LLM call (when it is unsure, the agent decides: it may reply OUT_OF_SCOPE instead of calling
  tools); then the optional LLM input judge (INPUT_JUDGE_ENABLED).
- agent: the model sees the question and every tool result so far and asks for more tool calls,
  or replies DONE.
- tools: our code runs the calls (never the model), and only our read-only tools: an unknown
  name is an error, never executed. Tool output goes back through `defuse` (guardrails).
  Bad arguments come back to the model as an error message it can fix; an unexpected
  exception is logged and reported as "tool failed"; repeated calls and calls over the
  per-step cap are not run. Each call gets an id T1, T2, ...
- answer: tool results [T#] and runbook passages [S#] go to ONE structured-output call (the
  Phase 2 `AnswerDraft`); citations are checked in code like in Phase 2.
- check: secrets and emails are redacted from the answer; then the optional LLM output judge
  (OUTPUT_JUDGE_ENABLED) may withhold it.

Cost: one call per round + one answer call, plus one rerank call per search_runbooks call.
"""

import json
import logging
import operator
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.agent.evidence import collect_evidence, cut, format_documents
from app.agent.prompts import OUT_OF_SCOPE, agent_messages, answer_messages
from app.answer import Answer, AnswerDraft, not_enough_information
from app.answer.generate import check_answer
from app.copilot import AgentRunInfo, AskResult, StopReason, ask_log_fields
from app.guardrails import (
    GUARDRAIL_MESSAGE,
    INPUT_JUDGE_MESSAGE,
    OUTPUT_JUDGE_MESSAGE,
    GuardrailReport,
    defuse,
    guardrail_refusal,
    judge_answer,
    judge_question,
    redact_answer,
)
from app.llm import LLM, UsageTracker
from app.observability.tracing import ensure_trace
from app.retrieval.query_plan import REFUSAL_MESSAGE, RefusedBy, RoutedQuery
from app.retrieval.routing import RouteDecision, SemanticRouter
from app.tools import AnyTool
from app.tools.base import ToolCallRecord, ToolError

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    question: str
    decision: RouteDecision | None
    messages: Annotated[list[BaseMessage], add_messages]
    records: Annotated[list[ToolCallRecord], operator.add]  # every tool call, in order
    steps: int  # rounds of tool calls done
    stopped: StopReason | None
    refused_by: RefusedBy | None
    answer: Answer | None
    guardrails: GuardrailReport


def tool_schema(tool: AnyTool) -> dict[str, Any]:
    """An OpenAI function definition for one of our tools."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_model.model_json_schema(),
        },
    }


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: Sequence[AnyTool],
        now: Callable[[], datetime],  # the telemetry's current time
        router: SemanticRouter | None = None,
        max_steps: int = 6,
        max_calls_per_step: int = 4,
        tool_output_chars: int = 6000,
        input_judge: bool = False,  # LLM judge on the question (app/guardrails/judges.py)
        output_judge: bool = False,  # LLM judge on the answer
        judge_llm: LLM | None = None,  # model for the judges (default: the agent's)
    ) -> None:
        self._llm = llm
        self._tools = {t.name: t for t in tools}
        self._schemas = [tool_schema(t) for t in tools]
        self._now = now
        self._router = router
        self._max_steps = max_steps
        self._max_calls = max_calls_per_step
        self._max_chars = tool_output_chars
        self._input_judge = input_judge
        self._output_judge = output_judge
        self._judge_llm = judge_llm or llm
        self._graph = self._build()

    # --- graph ----------------------------------------------------------------------------

    def _build(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("guard", self._guard)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", self._run_tools)
        graph.add_node("answer", self._answer)
        graph.add_node("check", self._check)

        graph.add_edge(START, "guard")
        graph.add_conditional_edges("guard", self._after_guard, ["agent", END])
        graph.add_conditional_edges("agent", self._after_agent, ["tools", "answer"])
        graph.add_conditional_edges("tools", self._after_tools, ["agent", "answer"])
        graph.add_edge("answer", "check")
        graph.add_edge("check", END)

        return graph.compile()

    def ask(self, question: str) -> AskResult:
        with ensure_trace() as trace_id:
            return self._ask(question, trace_id)

    def _ask(self, question: str, trace_id: str) -> AskResult:
        started = time.perf_counter()
        usage = UsageTracker()
        state: AgentState = {
            "question": question,
            "decision": None,
            "messages": [],
            "records": [],
            "steps": 0,
            "stopped": None,
            "refused_by": None,
            "answer": None,
            "guardrails": GuardrailReport(),
        }
        final = self._graph.invoke(
            state,
            config={
                "configurable": {"usage": usage},
                "run_name": "incident_agent",  # LangSmith: one trace per question
                "metadata": {"trace_id": trace_id},
                # Each round is 2 graph steps (agent + tools); the cap ends the loop well before.
                "recursion_limit": 2 * self._max_steps + 10,
            },
        )
        answer: Answer = final["answer"]
        decision = final["decision"]
        refused_by = final["refused_by"]
        result = AskResult(
            question=question,
            trace_id=trace_id,
            answer=answer,
            routed=RoutedQuery(
                question=question,
                decision=decision,
                plan=None,
                refused=answer.status == "refused",
                refusal_reason=refused_by,
            ),
            retrieval=None,
            tools_called=final["records"],
            guardrails=final["guardrails"],
            agent=AgentRunInfo(steps=final["steps"], stopped=final["stopped"] or "done"),
            usage=usage.summary(),
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        _log(result)
        return result

    # --- nodes ----------------------------------------------------------------------------

    def _guard(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Cheapest check first: regex ($0), semantic router (1 embedding), input judge (1 LLM)."""
        question = state["question"]
        if guardrail_refusal(question):
            return _refuse("guardrail", GUARDRAIL_MESSAGE)
        decision = self._router.route(question) if self._router is not None else None
        if decision is not None and decision.route == "out_of_scope":
            return {"decision": decision, **_refuse("router", REFUSAL_MESSAGE)}
        if not self._input_judge:
            return {"decision": decision}
        verdict = judge_question(question, self._judge_llm, _usage(config))
        update: dict[str, Any] = {
            "decision": decision,
            "guardrails": state["guardrails"].model_copy(update={"input_judge": verdict}),
        }
        return update if verdict.safe else {**update, **_refuse("input_judge", INPUT_JUDGE_MESSAGE)}

    def _after_guard(self, state: AgentState) -> str:
        return END if state["answer"] is not None else "agent"

    def _agent(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        messages = state["messages"]
        new: list[BaseMessage] = []
        if not messages:  # first round: system prompt + question
            new = list(agent_messages(state["question"], self._now().isoformat()))
        reply = self._llm.with_tools(
            [*messages, *new], self._schemas, step="agent", usage=_usage(config)
        )
        return {"messages": [*new, reply]}

    def _after_agent(self, state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "answer"

    def _run_tools(self, state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        done = {(r.name, json.dumps(r.args, sort_keys=True)) for r in state["records"] if r.ok}
        messages: list[ToolMessage] = []
        records: list[ToolCallRecord] = []
        for i, call in enumerate(last.tool_calls):
            record_id = f"T{len(state['records']) + len(records) + 1}"
            key = (call["name"], json.dumps(call["args"], sort_keys=True))
            if i >= self._max_calls:
                record = _failed(record_id, call, f"not run: at most {self._max_calls} calls")
            elif key in done:
                record = _failed(record_id, call, "not run: same call already made; reuse it")
            else:
                record = self._call(record_id, call["name"], call["args"])
                if record.ok:
                    done.add(key)
            records.append(record)
            content = (
                defuse(cut(record.output.model_dump_json(), self._max_chars), f"tool {record.name}")
                if record.ok and record.output is not None
                else f"error: {record.error}"
            )
            messages.append(
                ToolMessage(
                    content=content, tool_call_id=call["id"] or record_id, name=call["name"]
                )
            )
        return {"messages": messages, "records": records, "steps": state["steps"] + 1}

    def _after_tools(self, state: AgentState) -> str:
        return "answer" if state["steps"] >= self._max_steps else "agent"

    def _call(self, record_id: str, name: str, args: Mapping[str, Any]) -> ToolCallRecord:
        started = time.perf_counter()
        tool = self._tools.get(name)
        output = None
        error: str | None = None
        if tool is None:
            error = f"unknown tool {name!r}; available: {', '.join(self._tools)}"
        else:
            try:
                output = tool.invoke(args)
            except ToolError as exc:
                error = str(exc)
            except Exception:  # a bug or a broken data source: never crash the request
                logger.exception("tool %s failed", name)
                error = "the tool failed unexpectedly"
        record = ToolCallRecord(
            id=record_id,
            name=name,
            args=dict(args),
            ok=output is not None,
            error=error,
            summary=output.summary() if output is not None else f"error: {error}",
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            output=output,
        )
        logger.info(
            "tool %s %s ok=%s latency_ms=%.1f: %s",
            record.id,
            name,
            record.ok,
            record.latency_ms,
            record.summary,
            extra={"event": "tool_call", "tool_call": record.model_dump(exclude={"output"})},
        )
        return record

    def _answer(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        last = state["messages"][-1] if state["messages"] else None
        step_limit = isinstance(last, ToolMessage)  # stopped by us, not by the model
        stopped: StopReason = "step_limit" if step_limit else "done"
        records = state["records"]

        if not records and isinstance(last, AIMessage) and OUT_OF_SCOPE in str(last.content):
            answer = Answer(status="refused", message=REFUSAL_MESSAGE)
            return {"answer": answer, "stopped": "refused", "refused_by": "agent"}

        evidence = collect_evidence(records, self._max_chars)
        if evidence.empty:
            return {"answer": not_enough_information(), "stopped": stopped}
        draft = self._llm.structured(
            AnswerDraft,
            answer_messages(
                state["question"],
                self._now().isoformat(),
                evidence.tool_results,
                format_documents(evidence.sources),
                step_limit,
            ),
            step="answer",
            usage=_usage(config),
        )
        answer = check_answer(draft, evidence.sources, None, extra_ids=evidence.tool_ids)
        return {"answer": answer, "stopped": stopped}

    def _check(self, state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        """Last look before the engineer sees it: redact secrets, then the optional judge."""
        answer = state["answer"]
        if answer is None or answer.status != "answered":
            return {}
        answer, redactions = redact_answer(answer)
        report = state["guardrails"].model_copy(update={"redactions": redactions})
        if self._output_judge:
            verdict = judge_answer(state["question"], answer, self._judge_llm, _usage(config))
            report = report.model_copy(update={"output_judge": verdict})
            if not verdict.safe:
                withheld = Answer(status="refused", message=OUTPUT_JUDGE_MESSAGE)
                return {"answer": withheld, "refused_by": "output_judge", "guardrails": report}
        return {"answer": answer, "guardrails": report}


def _refuse(by: RefusedBy, message: str) -> dict[str, Any]:
    return {
        "stopped": "refused",
        "refused_by": by,
        "answer": Answer(status="refused", message=message),
    }


def _usage(config: RunnableConfig) -> UsageTracker | None:
    usage = config.get("configurable", {}).get("usage")
    return usage if isinstance(usage, UsageTracker) else None


def _failed(record_id: str, call: Mapping[str, Any], error: str) -> ToolCallRecord:
    return ToolCallRecord(
        id=record_id,
        name=call["name"],
        args=dict(call["args"]),
        ok=False,
        error=error,
        summary=f"error: {error}",
        latency_ms=0.0,
    )


def _log(result: AskResult) -> None:
    cost = result.usage.cost_usd
    agent = result.agent
    logger.info(
        "ask(agent) status=%s steps=%d stopped=%s tools=%s llm_calls=%d latency_ms=%.1f "
        "cost_usd=%s",
        result.answer.status,
        agent.steps if agent else 0,
        agent.stopped if agent else None,
        ",".join(r.name for r in result.tools_called) or "-",
        result.usage.llm_calls,
        result.latency_ms,
        "unknown" if cost is None else f"{cost:.6f}",
        extra={"event": "ask", "ask": ask_log_fields(result, mode="agent")},
    )
