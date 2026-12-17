"""The LangChain agent (Claude or Gemini + custom tools + RAG + memory + structured output).

How the agent thinks, step by step:
1. It receives the question plus the earlier conversation (memory).
2. The LLM (Claude or Gemini) reads the tool descriptions and decides which tool(s) to call.
3. Our Python tools run pandas and return real results.
4. Gemini may call more tools (e.g. group by region, then by product).
5. It finishes by filling a structured `FinalAnswer` (answer text, key
   metrics, follow-up questions) -- that's "structured output", so the UI
   always gets predictable fields instead of free-form text.

Memory: LangGraph's checkpointer saves each conversation under a
`thread_id`. We use one thread per dataset, so follow-up questions work and
two different datasets never see each other's history.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import plotly.graph_objects as go
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel, Field

from .analytics import DataAnalyzer
from .insights import Insight
from .llm import make_llm, refusal_text, structured_output_method  # noqa: F401  (make_llm re-exported)
from .profiler import DatasetProfile
from .rag import DatasetKnowledgeBase
from .schema import ColumnRoles
from .tools import ChartSink, build_tools


# ----------------------------------------------------------- structured outputs
class KeyMetric(BaseModel):
    label: str = Field(description="Short metric name, e.g. 'Total revenue'.")
    value: str = Field(description="Formatted value exactly as computed by a tool, e.g. '1,234,567.89'.")


class FinalAnswer(BaseModel):
    """Final answer to the user. Call this once you have all the numbers you need."""
    answer: str = Field(description="Clear answer in Markdown. Every number must come from a tool result.")
    key_metrics: list[KeyMetric] = Field(default_factory=list, description="Up to 4 headline numbers from tool results.")
    follow_up_questions: list[str] = Field(default_factory=list, description="Up to 3 useful follow-up questions.")


class AIInsight(BaseModel):
    title: str = Field(description="Short headline (max 10 words).")
    explanation: str = Field(description="One or two sentences using only the provided numbers.")
    recommendation: str = Field(description="One concrete business action.")


class InsightReport(BaseModel):
    executive_summary: str = Field(description="3-4 sentence summary for a manager.")
    insights: list[AIInsight] = Field(description="Exactly five insights.")


# ------------------------------------------------------------------ prompts
SYSTEM_TEMPLATE = """You are a senior AI business intelligence analyst.
You analyse the dataset "{dataset_name}" ({n_rows} rows, {n_cols} columns).

Columns and types:
{columns}

Detected business roles (use these by default): {roles}

RULES
- NEVER invent or estimate numbers. Every figure in your answer must come from a tool result in this conversation.
- Pick the right tool: totals -> sum_column; averages -> average_column; rankings/breakdowns -> group_by_aggregate;
  trends -> time_series_analysis; "why did X change" -> time_series_analysis then explain_change on 2-3 dimensions;
  unusual transactions -> find_anomalies; relationships -> correlation_analysis; customer groups -> customer_segmentation;
  predictions -> forecast_sales; visuals -> create_chart. Use search_dataset_knowledge to understand column meanings
  or business context, never as a source of exact numbers.
- Use exact column names. If a tool returns ERROR, read it, fix the arguments and try again.
- For follow-up questions ("what about the South?", "and last quarter?") reuse the context of the previous turns.
- If the data cannot answer the question, say so plainly and suggest what data would be needed.
- Correlation is not causation: say "associated with", not "caused by", unless the data proves it.
- Write concisely for a business user: lead with the answer, then 2-5 supporting bullet points.
  Format money with thousands separators. Mention when a time-series period may be partial.
- Finish by calling FinalAnswer exactly once."""

SYSTEM_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_TEMPLATE)])

INSIGHT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a senior business analyst. Write insights using ONLY the facts given. "
               "Do not invent numbers. Each insight needs a concrete recommendation."),
    ("human", "Dataset: {dataset_name}\n\nComputed facts:\n{facts}\n\nWrite an executive summary and five insights."),
])


# ------------------------------------------------------------------- agent
@dataclass
class AgentReply:
    answer: str
    key_metrics: list[dict[str, str]] = field(default_factory=list)
    follow_ups: list[str] = field(default_factory=list)
    charts: list[tuple[str, go.Figure]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def make_checkpointer() -> InMemorySaver:
    """Conversation memory. Our structured-output classes are explicitly allow-listed
    for (de)serialisation, as LangGraph requires for custom types."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=[
        (FinalAnswer.__module__, FinalAnswer.__name__),
        (KeyMetric.__module__, KeyMetric.__name__),
    ])
    return InMemorySaver(serde=serde)


class BIAgent:
    def __init__(self, analyzer: DataAnalyzer, roles: ColumnRoles, profile: DatasetProfile, dataset_name: str,
                 llm: BaseChatModel, knowledge_base: DatasetKnowledgeBase | None, checkpointer: Any):
        self.sink = ChartSink()
        retriever = knowledge_base.retrieve_text if knowledge_base else None
        self.tools = build_tools(analyzer, roles, self.sink, retriever=retriever)
        df = analyzer.df
        columns = "\n".join(f"- {c} ({t})" for c, t in df.dtypes.items())
        roles_txt = ", ".join(f"{k}={v}" for k, v in roles.as_dict().items() if v) or "none detected"
        system_message = SYSTEM_PROMPT.invoke({"dataset_name": dataset_name, "n_rows": f"{profile.n_rows:,}",
                                               "n_cols": profile.n_cols, "columns": columns,
                                               "roles": roles_txt}).to_messages()[0]
        self.graph = create_agent(
            model=llm,
            tools=self.tools,
            system_prompt=system_message,
            response_format=ToolStrategy(FinalAnswer),
            checkpointer=checkpointer,
            name="bi_agent",
        )

    def ask(self, question: str, thread_id: str) -> AgentReply:
        self.sink.clear()
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}
        result = self.graph.invoke({"messages": [HumanMessage(content=question)]}, config=config)
        messages = result.get("messages", [])
        # Only look at messages produced for *this* question.
        last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
        tool_calls = []
        for m in messages[last_human + 1:]:
            if isinstance(m, AIMessage):
                for tc in m.tool_calls:
                    if tc["name"] != "FinalAnswer":
                        tool_calls.append({"tool": tc["name"], "args": tc.get("args", {})})
        structured: FinalAnswer | None = result.get("structured_response")
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        refused = refusal_text(last_ai) if last_ai is not None else None
        if structured is None and refused:
            return AgentReply(answer=refused, charts=list(self.sink.charts), tool_calls=tool_calls)
        if structured is None:
            ai = next((m for m in reversed(messages) if isinstance(m, AIMessage) and m.text), None)
            text = ai.text if ai else "I couldn't produce an answer. Please rephrase the question."
            return AgentReply(answer=text, charts=list(self.sink.charts), tool_calls=tool_calls)
        return AgentReply(
            answer=structured.answer,
            key_metrics=[km.model_dump() for km in structured.key_metrics[:4]],
            follow_ups=structured.follow_up_questions[:3],
            charts=list(self.sink.charts),
            tool_calls=tool_calls,
        )


def ai_insight_report(llm: BaseChatModel, dataset_name: str, insights: list[Insight], extra_facts: str = "",
                      method: str = "function_calling") -> InsightReport:
    """Structured-output chain: prompt | llm.with_structured_output(InsightReport).
    Facts are pre-computed with pandas; the LLM only explains and recommends."""
    facts = "\n".join(f"- {i.title}: {i.detail}" for i in insights) + ("\n" + extra_facts if extra_facts else "")
    # method="json_schema" for Claude (native structured outputs, no forced tool call).
    chain = INSIGHT_PROMPT | llm.with_structured_output(InsightReport, method=method)
    return chain.invoke({"dataset_name": dataset_name, "facts": facts})
