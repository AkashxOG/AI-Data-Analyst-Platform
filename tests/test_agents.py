from langchain_core.messages import AIMessage, HumanMessage

from bi_copilot.agent import BIAgent, make_checkpointer
from bi_copilot.analytics import DataAnalyzer
from bi_copilot.demo_agent import DemoAssistant
from tests.fakes import ScriptedToolModel, tool_call


def _answer(text, cid):
    return AIMessage(content="", tool_calls=[tool_call("FinalAnswer", {"answer": text}, cid)])


def test_agent_calls_real_tools_and_returns_structured_answer(analyzer, roles, profile, sales_df):
    model = ScriptedToolModel(responses=[
        AIMessage(content="", tool_calls=[tool_call("sum_column", {"column": "revenue"}, "a")]),
        AIMessage(content="", tool_calls=[tool_call("FinalAnswer", {
            "answer": "Total revenue computed.", "key_metrics": [{"label": "Revenue", "value": "x"}],
            "follow_up_questions": ["By region?"]}, "b")]),
    ])
    agent = BIAgent(analyzer, roles, profile, "sales.csv", model, None, make_checkpointer())
    reply = agent.ask("What is my total revenue?", "ds1:0")
    assert reply.answer == "Total revenue computed."
    assert reply.tool_calls == [{"tool": "sum_column", "args": {"column": "revenue"}}]
    assert reply.follow_ups == ["By region?"]
    tool_msg = [m for m in model.seen[1] if m.type == "tool"][0]
    assert f"{sales_df['revenue'].sum():.2f}"[:6] in tool_msg.content


def test_memory_is_isolated_per_dataset_thread(analyzer, roles, profile):
    model = ScriptedToolModel(responses=[_answer("one", "1"), _answer("two", "2"), _answer("three", "3")])
    agent = BIAgent(analyzer, roles, profile, "sales.csv", model, None, make_checkpointer())
    agent.ask("question for dataset A", "datasetA:0")
    agent.ask("follow-up for dataset A", "datasetA:0")
    agent.ask("question for dataset B", "datasetB:0")
    humans = lambda i: [m.content for m in model.seen[i] if isinstance(m, HumanMessage)]  # noqa: E731
    assert humans(1) == ["question for dataset A", "follow-up for dataset A"]   # remembers A
    assert humans(2) == ["question for dataset B"]                              # B sees nothing of A


def test_demo_assistant_answers_core_questions(sales_df, roles):
    demo = DemoAssistant(DataAnalyzer(sales_df), roles)
    total = demo.ask("What is my total revenue?")
    assert f"{sales_df['revenue'].sum():,.2f}" in total.answer
    top = demo.ask("Which product has the highest sales?")
    best = sales_df.groupby("product")["revenue"].sum().idxmax()
    assert best in top.answer and top.charts
    assert demo.ask("Show monthly sales").charts
    assert "explain_change" in [t["tool"] for t in demo.ask("Why are sales decreasing?").tool_calls]
    assert "unusual transactions" in demo.ask("Find unusual transactions").answer
    assert demo.ask("Give me five important business insights").answer.count("**") >= 10
    assert str(sales_df["customer_id"].nunique()) in demo.ask("How many customers?").answer


def test_demo_follow_up_reuses_context(sales_df, roles):
    demo = DemoAssistant(DataAnalyzer(sales_df), roles)
    demo.ask("Average profit in the North region")
    south = demo.ask("and South?")
    expected = sales_df.loc[sales_df.region == "South", "profit"].mean()
    assert f"{expected:,.2f}" in south.answer
