import json

import pytest

from bi_copilot.rag import DatasetKnowledgeBase, FaissVectorStore, LocalHashingEmbeddings, build_documents
from bi_copilot.tools import ChartSink, build_tools


@pytest.fixture()
def tools(analyzer, roles):
    sink = ChartSink()
    return {t.name: t for t in build_tools(analyzer, roles, sink)}, sink


def test_tool_results_are_exact(tools, sales_df):
    t, _ = tools
    out = json.loads(t["sum_column"].invoke({"column": "revenue",
                                             "filters": [{"column": "region", "operator": "==", "value": "West"}]}))
    assert out["value"] == pytest.approx(sales_df.loc[sales_df.region == "West", "revenue"].sum(), rel=1e-6)


def test_in_filter_parses_comma_list(tools, sales_df):
    t, _ = tools
    out = json.loads(t["count_rows"].invoke({"column": "order_id",
                                             "filters": [{"column": "region", "operator": "in", "value": "North, South"}]}))
    assert out["value"] == int(sales_df.region.isin(["North", "South"]).sum())


def test_tool_errors_are_messages_not_crashes(tools):
    t, _ = tools
    assert t["sum_column"].invoke({"column": "nope"}).startswith("ERROR:")
    assert t["create_chart"].invoke({"chart_type": "scatter", "x": "revenue"}).startswith("ERROR:")


def test_chart_tools_fill_sink(tools):
    t, sink = tools
    t["time_series_analysis"].invoke({"value_column": "revenue"})
    t["create_chart"].invoke({"chart_type": "bar", "x": "region", "y": "revenue"})
    t["find_anomalies"].invoke({})
    assert len(sink.charts) == 3


def test_faiss_store_cosine_ranking():
    store = FaissVectorStore.from_texts(["monthly revenue totals", "customer region list", "weather in Paris"],
                                        LocalHashingEmbeddings())
    hits = store.similarity_search_with_score("revenue per month", k=3)
    assert hits[0][0].page_content == "monthly revenue totals"
    assert hits[0][1] >= hits[1][1] >= hits[2][1]
    assert store.as_retriever(search_kwargs={"k": 1}).invoke("weather")[0].page_content == "weather in Paris"


def test_knowledge_base_includes_columns_and_user_notes(sales_df, profile, roles):
    docs = build_documents(sales_df, profile, roles, "sales.csv", "Diwali sale happens in October and November.")
    kb = DatasetKnowledgeBase(docs, LocalHashingEmbeddings(), "local")
    assert len(kb.chunks) >= len(sales_df.columns)
    assert "discount" in kb.search("discount column", k=1)[0][0].page_content
    assert any(d.metadata["source"] == "user_notes" for d, _ in kb.search("when is the Diwali sale?", k=3))
