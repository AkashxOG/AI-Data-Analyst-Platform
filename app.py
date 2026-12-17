"""AI Business Intelligence - Streamlit entry point.

Run with:  streamlit run app.py

This file only handles the user interface. All calculations live in the
`bi_copilot` package, so they can be tested without a browser.
"""
from __future__ import annotations

import dataclasses
import hashlib
import html
import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bi_copilot import charts, ml
from bi_copilot.agent import BIAgent, ai_insight_report, make_checkpointer
from bi_copilot.llm import make_llm, structured_output_method
from bi_copilot.analytics import DataAnalyzer
from bi_copilot.config import SAMPLE_DATA_PATH, get_settings
from bi_copilot.data_loader import DataLoadError, dataset_id_from_bytes, load_dataframe
from bi_copilot.demo_agent import DemoAssistant
from bi_copilot.insights import fmt_num, generate_insights, kpis
from bi_copilot.profiler import profile_dataframe, quality_label
from bi_copilot.rag import DatasetKnowledgeBase, LocalHashingEmbeddings, build_documents, make_embeddings
from bi_copilot.reports import build_excel, build_pdf, build_summary_csv
from bi_copilot.schema import detect_roles
from bi_copilot.styles import CSS

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bi_copilot")

st.set_page_config(page_title="AI Business Intelligence", page_icon="✨", layout="wide", initial_sidebar_state="auto")
st.markdown(CSS, unsafe_allow_html=True)

BASE_SETTINGS = get_settings()
EXAMPLE_QUESTIONS = [
    "What is my total revenue?", "Which product has the highest sales?", "Show monthly sales.",
    "Why are sales decreasing?", "Find unusual transactions.", "Give me five important business insights.",
]


# =============================================================================
# Session helpers
# =============================================================================
def ss(key: str, default):
    if key not in st.session_state:
        st.session_state[key] = default() if callable(default) else default
    return st.session_state[key]


def short_hash(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


@st.cache_data(show_spinner=False, max_entries=8)
def load_cached(raw: bytes, filename: str, max_rows: int) -> pd.DataFrame:
    return load_dataframe(raw, filename, max_rows)


def dataset_state(did: str, df: pd.DataFrame, name: str) -> dict:
    """Everything derived from one dataset, computed once and kept per dataset id.
    This is what keeps datasets isolated: each has its own chat, memory thread,
    knowledge base and ML results."""
    store = ss("datasets", dict)
    if did not in store:
        roles = detect_roles(df)
        analyzer = DataAnalyzer(df)
        store[did] = {
            "name": name, "roles": roles, "analyzer": analyzer, "profile": profile_dataframe(df),
            "insights": generate_insights(df, roles), "kpis": kpis(df, roles),
            "demo": DemoAssistant(analyzer, roles), "chat": [], "thread_n": 0, "cache": {},
        }
    return store[did]


def memo(state: dict, key: str, fn):
    """Cache expensive per-dataset results (ML models) for the session."""
    if key not in state["cache"]:
        state["cache"][key] = fn()
    return state["cache"][key]


# =============================================================================
# Sidebar: data source, API key, RAG notes
# =============================================================================
with st.sidebar:
    st.markdown("## ✨ AI BI")
    st.caption("AI-powered data analyst")

    source = st.radio("Data source", ["Sample e-commerce dataset", "Upload my file"], key="source")
    raw, filename = None, None
    if source == "Upload my file":
        up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"],
                              help=f"Max {BASE_SETTINGS.max_upload_mb} MB")
        if up is not None:
            if up.size > BASE_SETTINGS.max_upload_mb * 1024 * 1024:
                st.error(f"File is larger than {BASE_SETTINGS.max_upload_mb} MB.")
            else:
                raw, filename = up.getvalue(), up.name
    else:
        if SAMPLE_DATA_PATH.exists():
            raw, filename = SAMPLE_DATA_PATH.read_bytes(), SAMPLE_DATA_PATH.name
        else:
            st.error("Sample data missing. Run: python scripts/generate_sample_data.py")

    st.divider()
    st.markdown("**🤖 AI provider**")
    KEY_HELP = "Kept only in this browser session's memory - never written to disk. For permanent use put it in a .env file."
    choice = st.radio("Model provider", ["Claude", "Gemini"], horizontal=True, key="provider_choice",
                      index=1 if BASE_SETTINGS.provider == "gemini" else 0)
    gemini_key = BASE_SETTINGS.google_api_key or (st.session_state.get("session_api_key") or "").strip() or None
    if choice == "Claude":
        claude_key, use_profile = BASE_SETTINGS.anthropic_api_key, False
        if claude_key:
            st.success("Anthropic API key loaded from environment / .env", icon="✅")
        else:
            use_profile = st.checkbox("Use my `ant auth login` sign-in", key="claude_profile",
                                      value=BASE_SETTINGS.llm_provider == "claude",
                                      help="Uses the credentials saved by the Anthropic CLI (`ant auth login`), "
                                           "so no API key is needed.")
            if not use_profile:
                claude_key = st.text_input("Anthropic API key (optional)", type="password", key="session_claude_key",
                                           help=KEY_HELP).strip() or None
        active = "claude" if (claude_key or use_profile) else "none"
        settings = dataclasses.replace(BASE_SETTINGS, anthropic_api_key=claude_key, google_api_key=gemini_key,
                                       llm_provider=active)
    else:
        if BASE_SETTINGS.google_api_key:
            st.success("Gemini API key loaded from environment / .env", icon="✅")
        else:
            gemini_key = st.text_input("Gemini API key (optional)", type="password", key="session_api_key",
                                       help=KEY_HELP).strip() or None
        settings = dataclasses.replace(BASE_SETTINGS, google_api_key=gemini_key,
                                       llm_provider="gemini" if gemini_key else "none")
    if settings.ai_enabled:
        st.caption(f"Model: `{settings.model_label}`")
    else:
        st.info("No credentials: running in **demo mode** (offline keyword assistant, same exact calculations).", icon="🧪")

    st.divider()
    st.markdown("**📚 Business notes (RAG)**")
    notes = st.text_area("Describe columns or business context", key="business_notes", height=110,
                         placeholder="e.g. 'revenue is in INR after discount. Q4 has the Diwali sale. "
                                     "Central region launched in 2024.'",
                         help="Added to the FAISS knowledge base the AI can search.")

if raw is None:
    st.markdown('<div class="hero"><h1>AI Business Intelligence</h1>'
                '<p>Upload a CSV or Excel file in the sidebar to get started.</p></div>', unsafe_allow_html=True)
    st.stop()

try:
    df = load_cached(raw, filename, settings.max_rows)
except DataLoadError as exc:
    st.error(f"❌ {exc}")
    st.stop()

did = dataset_id_from_bytes(raw)
state = dataset_state(did, df, filename)
roles, analyzer, profile = state["roles"], state["analyzer"], state["profile"]

with st.sidebar:
    st.divider()
    st.markdown("**🗂️ Active dataset**")
    st.caption(f"`{filename}` · {profile.n_rows:,} rows · id `{did}`")
    with st.expander("Detected column roles"):
        st.json({k: v for k, v in roles.as_dict().items()})


# =============================================================================
# Knowledge base + agent (built lazily, cached per dataset/key/notes)
# =============================================================================
def get_knowledge_base() -> DatasetKnowledgeBase:
    # Anthropic has no embeddings API, so RAG uses Gemini embeddings when a Google key
    # exists and offline local embeddings otherwise - whichever model answers questions.
    emb_mode = "gemini" if settings.google_api_key else "local"
    key = short_hash(did, notes, emb_mode, settings.embedding_model)
    if state.get("kb_key") != key:
        docs = build_documents(df, profile, roles, filename, notes or "")
        with st.spinner("Building FAISS knowledge base..."):
            try:
                emb, label = make_embeddings(settings.google_api_key, settings.embedding_model)
                kb = DatasetKnowledgeBase(docs, emb, label)
            except Exception as exc:  # network / quota / invalid key
                log.warning("Gemini embeddings failed, falling back to local: %s", exc)
                st.toast(f"Gemini embeddings unavailable ({type(exc).__name__}); using local embeddings.", icon="⚠️")
                kb = DatasetKnowledgeBase(docs, LocalHashingEmbeddings(), "Local hashing (fallback)")
        state["kb"], state["kb_key"] = kb, key
    return state["kb"]


def get_agent() -> BIAgent:
    key = short_hash(did, settings.provider, settings.model_label, settings.anthropic_api_key,
                     settings.google_api_key, state.get("kb_key"))
    if state.get("agent_key") != key:
        state["agent"] = BIAgent(analyzer, roles, profile, filename, make_llm(settings),
                                      get_knowledge_base(), ss("checkpointer", make_checkpointer))
        state["agent_key"] = key
    return state["agent"]


def ask_assistant(question: str) -> dict:
    """Route a question to Claude/Gemini (if configured) or the demo assistant."""
    if settings.ai_enabled:
        try:
            get_knowledge_base()
            # One memory thread per dataset *and* provider, so switching provider
            # starts a clean conversation instead of mixing two models' messages.
            reply = get_agent().ask(question, thread_id=f"{did}:{settings.provider}:{state['thread_n']}")
            mode = settings.provider
        except Exception as exc:
            log.exception("Agent failed")
            reply = state["demo"].ask(question)
            reply.answer = (f"⚠️ {settings.provider.title()} request failed (`{type(exc).__name__}: {str(exc)[:200]}`). "
                            f"Answered with the offline assistant instead.\n\n" + reply.answer)
            mode = "demo"
    else:
        reply = state["demo"].ask(question)
        mode = "demo"
    return {"role": "assistant", "content": reply.answer, "charts": reply.charts, "metrics": reply.key_metrics,
            "tools": reply.tool_calls, "follow_ups": reply.follow_ups, "mode": mode}


# =============================================================================
# UI helpers
# =============================================================================
def kpi_card(label: str, value: str, delta: float | None = None, delta_label: str = "") -> str:
    d = ""
    if delta is not None:
        cls = "up" if delta > 0 else "down" if delta < 0 else "flat"
        arrow = "▲" if delta > 0 else "▼" if delta < 0 else "●"
        d = f'<div class="delta {cls}">{arrow} {abs(delta):.1f}% {html.escape(delta_label)}</div>'
    return f'<div class="kpi"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div>{d}</div>'


def section(title: str) -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def show_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def insight_cards(items) -> None:
    for i in items:
        st.markdown(f'<div class="insight {i.kind}"><b>{html.escape(i.title)}</b><br>'
                    f'<span>{html.escape(i.detail)}</span></div>', unsafe_allow_html=True)


# =============================================================================
# Header
# =============================================================================
mode_pill = (f'<span class="pill ai">● {settings.provider.title()} · {html.escape(settings.model_label)}</span>' if settings.ai_enabled
             else '<span class="pill demo">● Demo mode</span>')
st.markdown(
    f'<div class="hero"><h1>AI Business Intelligence</h1>'
    f'<p>Ask questions about your data in plain English. Every number is computed with pandas — never guessed.</p>'
    f'<div style="margin-top:.7rem">{mode_pill}<span class="pill info">{html.escape(filename)}</span>'
    f'<span class="pill info">{profile.n_rows:,} rows × {profile.n_cols} cols</span>'
    f'<span class="pill info">Quality {profile.quality_score:.1f}/100</span></div></div>',
    unsafe_allow_html=True)

tab_dash, tab_chat, tab_data, tab_ml, tab_kb, tab_rep = st.tabs(
    ["📊 Dashboard", "🤖 AI Assistant", "🔍 Data Analysis", "🧠 Machine Learning", "📚 Knowledge Base", "📄 Reports"],
    key="main_tabs")

# =============================================================================
# 1) DASHBOARD
# =============================================================================
with tab_dash:
    view = df
    rev, date = roles.revenue, roles.date
    with st.expander("🎛️ Dashboard filters", expanded=False):
        fcols = st.columns(3)
        if date:
            dmin, dmax = df[date].min().date(), df[date].max().date()
            rng = fcols[0].date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax, key=f"dr_{did}")
            if isinstance(rng, tuple) and len(rng) == 2:
                view = view[(view[date].dt.date >= rng[0]) & (view[date].dt.date <= rng[1])]
        for col_slot, role in zip(fcols[1:], ["region", "category"]):
            col = getattr(roles, role)
            if col:
                opts = sorted(df[col].dropna().astype(str).unique())
                sel = col_slot.multiselect(col.title(), opts, key=f"f_{role}_{did}")
                if sel:
                    view = view[view[col].astype(str).isin(sel)]
    if view.empty:
        st.warning("No rows match the selected filters.")
    else:
        k = kpis(view, roles)
        cards = []
        if "revenue" in k:
            cards.append(kpi_card("Total revenue", fmt_num(k["revenue"]), k.get("mom_growth_pct"), "vs prev. month"))
        if "profit" in k:
            cards.append(kpi_card("Profit", fmt_num(k["profit"]), None))
        if "margin_pct" in k:
            cards.append(kpi_card("Profit margin", f"{k['margin_pct']:.1f}%"))
        if "avg_order_value" in k:
            cards.append(kpi_card("Avg order value", fmt_num(k["avg_order_value"])))
        if "customers" in k:
            cards.append(kpi_card("Customers", f"{int(k['customers']):,}"))
        if "units" in k:
            cards.append(kpi_card("Units sold", fmt_num(k["units"])))
        if not cards:
            cards = [kpi_card("Rows", f"{len(view):,}"), kpi_card("Columns", str(view.shape[1]))]
            for c in analyzer.numeric_columns[:4]:
                # Average, not sum: summing unknown columns (age, scores...) is often meaningless.
                cards.append(kpi_card(f"Avg {c}", fmt_num(view[c].mean())))
        st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

        if rev:
            c1, c2 = st.columns([3, 2])
            with c1:
                if date:
                    show_chart(charts.trend_chart(view, date, rev, title=f"Monthly {rev} trend"), "d_trend")
                elif roles.category:
                    show_chart(charts.bar_chart(view, roles.category, rev, horizontal=False), "d_cat0")
            with c2:
                dim = roles.region or roles.category
                if dim:
                    show_chart(charts.donut_chart(view, dim, rev, title=f"{rev.title()} by {dim}"), "d_donut")
            c3, c4 = st.columns(2)
            with c3:
                if roles.product:
                    show_chart(charts.bar_chart(view, roles.product, rev, 10, f"Product performance ({rev})"), "d_prod")
            with c4:
                if date and roles.category:
                    show_chart(charts.stacked_area(view, date, rev, roles.category, title=f"{rev.title()} by {roles.category}"), "d_area")
                elif roles.region:
                    show_chart(charts.bar_chart(view, roles.region, rev, 10, horizontal=False), "d_reg")

            if roles.region:
                section("🌍 Regional analysis")
                agg = {rev: "sum"}
                if roles.profit:
                    agg[roles.profit] = "sum"
                reg = view.groupby(roles.region).agg(agg)
                reg["orders"] = view.groupby(roles.region).size()
                if roles.profit:
                    reg["margin_%"] = (100 * reg[roles.profit] / reg[rev]).round(1)
                reg["share_%"] = (100 * reg[rev] / reg[rev].sum()).round(1)
                r1, r2 = st.columns([2, 3])
                r1.dataframe(reg.sort_values(rev, ascending=False).style.format(precision=1, thousands=","), width="stretch")
                if "city" in view.columns:
                    with r2:
                        show_chart(charts.bar_chart(view, "city", rev, 12, f"Top cities by {rev}", horizontal=False), "d_city")

            if roles.customer:
                section("👥 Customer insights")
                cust = view.groupby(roles.customer)[rev].agg(["sum", "count"]).sort_values("sum", ascending=False)
                n = len(cust)
                top20 = 100 * cust["sum"].head(max(1, int(n * 0.2))).sum() / cust["sum"].sum()
                repeat = 100 * (cust["count"] > 1).mean()
                m1, m2, m3 = st.columns(3)
                m1.metric("Active customers", f"{n:,}")
                m2.metric("Revenue from top 20% customers", f"{top20:.1f}%")
                m3.metric("Repeat customers", f"{repeat:.1f}%")
                cc1, cc2 = st.columns(2)
                with cc1:
                    top = cust.head(10).reset_index()
                    fig = go.Figure(go.Bar(x=top["sum"][::-1], y=top[roles.customer][::-1].astype(str), orientation="h",
                                           marker_color="#8b5cf6"))
                    show_chart(charts.style(fig, "Top 10 customers by spend"), "d_topcust")
                with cc2:
                    seg_col = next((c for c in view.columns if "segment" in c.lower() and c != roles.customer), None)
                    if seg_col:
                        show_chart(charts.donut_chart(view, seg_col, rev, f"{rev.title()} by {seg_col}"), "d_seg")
                    else:
                        fig = go.Figure(go.Histogram(x=cust["count"], marker_color="#3b82f6", nbinsx=30))
                        show_chart(charts.style(fig, "Orders per customer"), "d_opc")
        else:
            st.info("No revenue/sales column was detected, so showing generic charts. "
                    "Rename your sales column to include 'revenue' or 'sales' for the full dashboard.")
            num = analyzer.numeric_columns
            cols = st.columns(2)
            for i, c in enumerate(num[:4]):
                with cols[i % 2]:
                    show_chart(charts.figure_from_spec(analyzer, {"chart_type": "histogram", "x": c}), f"d_gen_{i}")

        section("💡 Key insights")
        ins = generate_insights(view, roles) if len(view) != len(df) else state["insights"]
        insight_cards(ins)
        if settings.ai_enabled:
            if st.button("✨ Generate AI executive summary", key="ai_summary_btn"):
                with st.spinner(f"{settings.provider.title()} is writing insights from the computed facts..."):
                    try:
                        report = ai_insight_report(make_llm(settings), filename, state["insights"],
                                                   method=structured_output_method(settings))
                        state["ai_report"] = report
                    except Exception as exc:
                        st.error(f"{settings.provider.title()} request failed: {exc}")
            if state.get("ai_report"):
                rep = state["ai_report"]
                st.markdown(f'<div class="glass"><b>Executive summary</b><br>{html.escape(rep.executive_summary)}</div>',
                            unsafe_allow_html=True)
                for i, x in enumerate(rep.insights, 1):
                    st.markdown(f"**{i}. {x.title}** — {x.explanation}  \n➡️ *{x.recommendation}*")
        else:
            st.caption("Connect Claude or Gemini in the sidebar to get an AI-written executive summary with recommendations.")

# =============================================================================
# 2) AI ASSISTANT CHAT
# =============================================================================
with tab_chat:
    chat = state["chat"]
    top_l, top_r = st.columns([5, 1])
    with top_l:
        if settings.ai_enabled:
            st.caption(f"🤖 {settings.provider.title()} agent (`{settings.model_label}`) with 17 analysis tools, "
                       "FAISS knowledge search and memory for this dataset.")
        else:
            st.caption("🧪 Demo mode: an offline keyword assistant answers using the same exact pandas tools. "
                       "Connect Claude or Gemini in the sidebar for full natural-language reasoning.")
    with top_r:
        if st.button("🗑️ Clear chat", key="clear_chat", width="stretch"):
            state["chat"] = []
            state["thread_n"] += 1          # new memory thread = forget previous turns
            state["demo"].state = type(state["demo"].state)()
            st.rerun()

    if not chat:
        st.markdown("##### Try one of these")
        ex_cols = st.columns(3)
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            if ex_cols[i % 3].button(q, key=f"ex_{i}", width="stretch"):
                st.session_state["pending_q"] = q
                st.rerun()

    for mi, msg in enumerate(chat):
        with st.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "user" else "✨"):
            st.markdown(msg["content"], unsafe_allow_html=msg["role"] == "assistant")
            if msg.get("metrics"):
                cards = "".join(kpi_card(m["label"], m["value"]) for m in msg["metrics"])
                st.markdown(f'<div class="kpi-grid compact">{cards}</div>', unsafe_allow_html=True)
            for ci, (title, fig) in enumerate(msg.get("charts", [])):
                show_chart(fig, f"chat_{did}_{mi}_{ci}")
            if msg.get("tools"):
                with st.expander(f"🔧 Tools used ({len(msg['tools'])}) · {msg.get('mode', '')}"):
                    for t in msg["tools"]:
                        st.code(f"{t['tool']}({', '.join(f'{k}={v!r}' for k, v in t['args'].items())})", language="python")
            if mi == len(chat) - 1 and msg.get("follow_ups"):
                fu_cols = st.columns(len(msg["follow_ups"]))
                for fi, q in enumerate(msg["follow_ups"]):
                    if fu_cols[fi].button(f"↪ {q}", key=f"fu_{mi}_{fi}", width="stretch"):
                        st.session_state["pending_q"] = q
                        st.rerun()

    typed = st.chat_input("Ask about your data… e.g. 'Which region has the highest profit?'", key="chat_input")
    question = typed or st.session_state.pop("pending_q", None)
    if question:
        chat.append({"role": "user", "content": question})
        with st.spinner("Analysing…"):
            chat.append(ask_assistant(question))
        st.rerun()

# =============================================================================
# 3) DATA ANALYSIS
# =============================================================================
with tab_data:
    c = st.columns(5)
    c[0].metric("Rows", f"{profile.n_rows:,}")
    c[1].metric("Columns", profile.n_cols)
    c[2].metric("Missing cells", f"{profile.missing_total:,}")
    c[3].metric("Duplicate rows", f"{profile.duplicate_rows:,}")
    c[4].metric("Memory", f"{profile.memory_mb} MB")

    q1, q2 = st.columns([1, 2])
    with q1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=profile.quality_score, number={"suffix": "/100"},
            title={"text": f"Data quality · {quality_label(profile.quality_score)}"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#8b5cf6"}, "bgcolor": "rgba(0,0,0,0)",
                   "steps": [{"range": [0, 50], "color": "rgba(244,63,94,.25)"},
                             {"range": [50, 75], "color": "rgba(251,191,36,.2)"},
                             {"range": [75, 100], "color": "rgba(34,197,94,.18)"}]}))
        show_chart(charts.style(gauge, height=280), "q_gauge")
    with q2:
        bd = profile.quality_breakdown
        fig = go.Figure(go.Bar(x=list(bd.values()), y=[k.title() for k in bd], orientation="h",
                               marker_color=["#8b5cf6", "#3b82f6", "#22d3ee"], text=[f"{v}%" for v in bd.values()],
                               textposition="auto"))
        fig.update_xaxes(range=[0, 100])
        show_chart(charts.style(fig, "Quality breakdown", height=280), "q_bd")
    if profile.quality_issues:
        with st.expander(f"⚠️ {len(profile.quality_issues)} data quality notes"):
            for issue in profile.quality_issues:
                st.markdown(f"- {issue}")

    section("Column profile")
    st.dataframe(profile.dtypes, width="stretch", hide_index=True)
    miss = profile.missing_by_column[profile.missing_by_column > 0].sort_values(ascending=False)
    if not miss.empty:
        fig = go.Figure(go.Bar(x=miss.index.astype(str), y=miss.values, marker_color="#f472b6"))
        show_chart(charts.style(fig, "Missing values by column", height=300), "q_miss")
    section("Numerical statistics")
    if not profile.numeric_stats.empty:
        st.dataframe(profile.numeric_stats, width="stretch")
    if not profile.categorical_summary.empty:
        section("Categorical columns")
        st.dataframe(profile.categorical_summary, width="stretch", hide_index=True)
    if len(analyzer.numeric_columns) >= 2:
        section("Correlation")
        show_chart(charts.heatmap(df[analyzer.numeric_columns].corr()), "q_corr")
    section("Data preview")
    st.dataframe(df.head(200), width="stretch", height=320)
    if profile.duplicate_rows:
        with st.expander(f"Show {profile.duplicate_rows} duplicate rows"):
            st.dataframe(df[df.duplicated(keep=False)].sort_values(list(df.columns[:2])), width="stretch")

# =============================================================================
# 4) MACHINE LEARNING
# =============================================================================
with tab_ml:
    st.caption("All models run locally with scikit-learn — no API key required.")

    section("👥 Customer segmentation · KMeans on RFM")
    if roles.customer and roles.revenue:
        try:
            seg = memo(state, "seg", lambda: ml.customer_segmentation(df, roles.customer, roles.revenue, roles.date))
            st.markdown(f"Found **{seg.k} segments** (best silhouette score **{seg.silhouette}** among k = 3–6). "
                        "*Recency* = days since last order, *Frequency* = number of orders, *Monetary* = total spend.")
            s1, s2 = st.columns([3, 2])
            with s1:
                show_chart(charts.segment_scatter(seg.customers), "ml_seg")
            with s2:
                show_chart(charts.segment_donut(seg.summary), "ml_seg_d")
            st.dataframe(seg.summary.style.format(precision=1, thousands=","), width="stretch", hide_index=True)
        except ml.MLError as exc:
            st.info(f"Segmentation not available: {exc}")
    else:
        st.info("Segmentation needs a customer ID column and a revenue column.")

    section("🚨 Anomaly detection · Isolation Forest")
    if len(analyzer.numeric_columns) >= 1:
        a1, a2 = st.columns([1, 2])
        default_cols = [c for c in [roles.quantity, roles.revenue, roles.profit, "discount", "unit_price"]
                        if c and c in analyzer.numeric_columns] or analyzer.numeric_columns[:4]
        with a1:
            cont = st.slider("Expected share of anomalies", 0.005, 0.10, 0.01, 0.005, format="%.3f", key="cont",
                             help="Isolation Forest 'contamination': roughly what fraction of rows you expect to be unusual.")
            feat = st.multiselect("Columns to analyse", analyzer.numeric_columns, default=default_cols, key=f"anom_cols_{did}")
        if feat:
            try:
                scored = memo(state, f"anom_{cont}_{'|'.join(feat)}", lambda: ml.detect_anomalies(df, feat, cont))
                anom = scored[scored["is_anomaly"]].sort_values("anomaly_score", ascending=False)
                with a1:
                    st.metric("Anomalies flagged", f"{len(anom):,}", f"{100 * len(anom) / len(df):.2f}% of rows",
                              delta_color="off")
                with a2:
                    x = feat[0]
                    y = feat[1] if len(feat) > 1 else feat[0]
                    show_chart(charts.anomaly_scatter(scored, x, y), "ml_anom")
                st.dataframe(anom.head(100), width="stretch", height=300,
                             column_config={c: st.column_config.DatetimeColumn(format="YYYY-MM-DD")
                                            for c in analyzer.datetime_columns})
            except ml.MLError as exc:
                st.info(str(exc))

    section("📈 Sales forecast")
    if roles.date and roles.revenue:
        horizon = st.slider("Months to forecast", 1, 12, 3, key="horizon")
        try:
            fc = memo(state, f"fc_{horizon}", lambda: ml.sales_forecast(df, roles.date, roles.revenue, horizon))
            show_chart(charts.forecast_chart(fc.history, fc.forecast, f"{roles.revenue.title()} forecast"), "ml_fc")
            mape_txt = " · ".join(f"{k}: {v}%" for k, v in fc.candidates.items())
            st.markdown(f"Selected model: **{fc.method}** · backtest MAPE **{fc.backtest_mape}%** "
                        f"(lower is better; candidates — {mape_txt}). The shaded band is an ~80% interval. "
                        "This is a trend projection: it does not know about future promotions, seasonality changes or market events.")
            st.dataframe(fc.forecast.assign(period=fc.forecast["period"].dt.strftime("%b %Y")),
                         width="stretch", hide_index=True)
        except ml.MLError as exc:
            st.info(f"Forecast not available: {exc}")
    else:
        st.info("Forecasting needs a date column and a revenue column.")

# =============================================================================
# 5) KNOWLEDGE BASE (RAG)
# =============================================================================
with tab_kb:
    st.markdown("The assistant's **RAG knowledge base** stores *descriptions* of your data (metadata, column meanings, "
                "quality notes, summaries and your business notes) in a **FAISS** vector index. The AI searches it for "
                "context. Exact numbers always come from the pandas tools, not from here.")
    kb = get_knowledge_base()
    k1, k2, k3 = st.columns(3)
    k1.metric("Chunks indexed", len(kb.chunks))
    k2.metric("Embeddings", kb.embeddings_label.split(" (")[0])
    k3.metric("Vector dimension", kb.store.index.d if kb.store.index is not None else 0)
    query = st.text_input("Test a retrieval query", "What does the discount column contain?", key="kb_query")
    if query:
        for d, score in kb.search(query, k=4):
            st.markdown(f'<div class="insight"><b>{html.escape(str(d.metadata.get("source")))}</b> · similarity '
                        f'{score:.2f}<br><span>{html.escape(d.page_content[:600])}</span></div>', unsafe_allow_html=True)
    with st.expander("Browse all chunks"):
        st.dataframe(pd.DataFrame([{"source": c.metadata.get("source"), "text": c.page_content} for c in kb.chunks]),
                     width="stretch", hide_index=True)

# =============================================================================
# 6) REPORTS
# =============================================================================
with tab_rep:
    st.markdown("Generate downloadable reports from the current dataset.")
    o1, o2 = st.columns(2)
    inc_chat = o1.checkbox("Include assistant Q&A log in PDF", value=bool(state["chat"]), key="inc_chat")
    inc_ai = o2.checkbox("Include AI executive summary in PDF", value=False, key="inc_ai",
                         disabled=not settings.ai_enabled,
                         help=None if settings.ai_enabled else "Requires Claude or Gemini to be connected.")
    if st.button("📄 Generate reports", type="primary", key="gen_reports"):
        with st.spinner("Building PDF, Excel and CSV reports..."):
            try:
                ai_summary = None
                if inc_ai and settings.ai_enabled:
                    rep = state.get("ai_report") or ai_insight_report(make_llm(settings), filename, state["insights"],
                                                                      method=structured_output_method(settings))
                    state["ai_report"] = rep
                    ai_summary = rep.executive_summary
                pdf = build_pdf(df, profile, roles, state["insights"], state["kpis"], filename,
                                state["chat"] if inc_chat else None, ai_summary)
                sheets = {
                    "KPIs": pd.DataFrame([{"metric": k, "value": v} for k, v in state["kpis"].items()]),
                    "Insights": pd.DataFrame([{"title": i.title, "detail": i.detail} for i in state["insights"]]),
                    "Column profile": profile.dtypes,
                    "Numeric stats": profile.numeric_stats.reset_index(names="column") if not profile.numeric_stats.empty else pd.DataFrame(),
                }
                if roles.revenue and roles.date:
                    m = df.set_index(roles.date)[roles.revenue].resample("MS").sum().reset_index()
                    sheets["Monthly trend"] = m
                for role in ["product", "region", "category"]:
                    col = getattr(roles, role)
                    if col and roles.revenue:
                        sheets[f"By {role}"] = df.groupby(col)[roles.revenue].agg(["sum", "mean", "count"]).sort_values(
                            "sum", ascending=False).reset_index()
                num_default = [c for c in [roles.quantity, roles.revenue, roles.profit] if c] or analyzer.numeric_columns[:4]
                scored = None
                if num_default and len(df) >= 20:
                    scored = memo(state, "anom_report", lambda: ml.detect_anomalies(df, num_default, 0.01))
                    sheets["Anomalies"] = scored[scored["is_anomaly"]].sort_values("anomaly_score", ascending=False)
                if "seg" in state["cache"]:
                    sheets["Segments"] = state["cache"]["seg"].summary
                sheets["Data"] = df.head(100_000)
                state["reports"] = {
                    "pdf": pdf, "xlsx": build_excel(sheets),
                    "csv": build_summary_csv(state["kpis"], state["insights"], profile),
                    "data_csv": (scored if scored is not None else df).to_csv(index=False).encode("utf-8"),
                }
                st.success("Reports ready.")
            except Exception as exc:
                log.exception("Report generation failed")
                st.error(f"Report generation failed: {exc}")
    reps = state.get("reports")
    if reps:
        base = filename.rsplit(".", 1)[0]
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("⬇️ PDF report", reps["pdf"], f"{base}_report.pdf", "application/pdf", width="stretch")
        d2.download_button("⬇️ Excel workbook", reps["xlsx"], f"{base}_report.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
        d3.download_button("⬇️ Summary CSV", reps["csv"], f"{base}_summary.csv", "text/csv", width="stretch")
        d4.download_button("⬇️ Data + anomaly flags CSV", reps["data_csv"], f"{base}_scored.csv", "text/csv", width="stretch")
