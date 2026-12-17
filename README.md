# ✨ AI Business Intelligence

An AI-powered data analyst. Upload a CSV or Excel file and get an automatic data-quality report, an interactive
dashboard, machine-learning insights and a chat assistant that answers business questions in plain English.
**Every number comes from a real pandas calculation. The AI never guesses figures and never runs code it wrote.**

## Features

| Area | What it does |
|---|---|
| Data upload | CSV (auto-detects `,` `;` `|` and tab, plus several text encodings) and Excel (`.xlsx`, `.xls`), with size and row limits and friendly errors |
| Automatic analysis | Rows/columns, missing values, duplicates, data types, numeric statistics, categorical summary, quality score (completeness, uniqueness, consistency) |
| AI assistant | LangChain `create_agent` + **Claude or Gemini** + **17 custom tools** + structured output (`FinalAnswer`) |
| Custom tools | sum, average, max, min, count, group by, filter, correlation, outliers, Isolation Forest anomalies, time series, change drivers ("why did sales drop?"), charts, segmentation, forecast, knowledge search |
| RAG | Metadata, column descriptions, quality notes, summaries and your own business notes → `RecursiveCharacterTextSplitter` → embeddings (Gemini if a Google key is set, otherwise local) → **FAISS** |
| Memory | LangGraph checkpointer; one thread per dataset, so follow-ups work and datasets never mix |
| Dashboard | KPI cards, revenue trend, product performance, regional analysis, category mix, customer insights, filters |
| Machine learning | KMeans RFM customer segmentation, Isolation Forest anomaly detection, a sales forecast chosen by backtest |
| Reports | PDF (with charts), multi-sheet Excel, summary CSV, and the data with anomaly flags as CSV |
| Demo mode | Works with **no API key**: an offline keyword assistant uses the same exact tools, with local embeddings for RAG |

## Quick start

```bash
cd ai-bi-copilot
python3 -m venv .venv            # Python 3.11–3.13 recommended
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then choose a model provider (optional - see below)
streamlit run app.py
```

### Connecting an AI model (optional)

**Claude (Anthropic)** - the default when configured. Model: `claude-opus-5-5`.

```bash
ant auth login                   # browser sign-in, no key to copy; then set LLM_PROVIDER=claude in .env
# or put ANTHROPIC_API_KEY=... in .env
```

> If you use Claude Code and it warns that its own `/login` is expiring or has ended, run `/login` there first.
> Otherwise Claude Code may switch to this `ant` sign-in without asking, which sends the conversation so far
> to your Console organization and bills it there.

**Gemini (Google)** - put `GOOGLE_API_KEY=...` in `.env` (and `LLM_PROVIDER=gemini` if you also have Claude configured).

You can also choose the provider and paste a key in the sidebar. The key is kept only in that browser session.

Open http://localhost:8501. The sample e-commerce dataset loads automatically.
To regenerate it, run `python scripts/generate_sample_data.py`.

You can also paste a key into the sidebar. It is kept only in that browser session's memory and is never written to disk.

## Tests

```bash
python -m pytest
```

The tests cover loading, profiling, every calculation, code-injection safety, the ML models, the tools, the FAISS store,
the RAG retrieval, the agent loop and memory isolation (using a scripted model instead of Gemini), the demo assistant,
the reports, and a full headless run of the Streamlit app.

## Project structure

```
app.py                     Streamlit UI (dashboard, chat, analysis, ML, knowledge base, reports)
bi_copilot/
  config.py                settings from env / .env (API key never hard-coded)
  data_loader.py           safe CSV/Excel parsing, date detection, dataset fingerprint
  schema.py                detects which column is revenue / date / product / region / customer
  profiler.py              automatic analysis + data-quality score
  analytics.py             the calculation engine (pandas only, allow-listed operations)
  tools.py                 LangChain tools wrapping analytics + ML
  rag.py                   knowledge documents, text splitting, embeddings, FAISS vector store
  agent.py                 LangChain agent: prompt, tools, structured output, memory
  llm.py                   chat-model factory (Claude or Gemini) and Claude-specific handling
  demo_agent.py            offline keyword assistant for demo mode
  insights.py              rule-based business insights and KPIs
  ml.py                    KMeans segmentation, Isolation Forest, forecasting
  charts.py                Plotly charts with one dark theme
  reports.py               PDF / Excel / CSV export
  styles.py                custom CSS (glassmorphism dark theme)
scripts/generate_sample_data.py   synthetic e-commerce data with trends and planted anomalies
tests/                     pytest suite
```

## Key design decisions (in plain language)

- **The AI chooses, Python calculates.** Claude or Gemini only decides *which* tool to call and *with which column*. The tool runs
  pandas and returns the real result. That's why answers can't contain made-up numbers.
- **No arbitrary code.** There is no `eval()`, no `df.query()` and no Python REPL tool. Filters use a fixed list of
  operators (`==`, `>`, `in`, `between`…) applied with boolean masks.
- **RAG is for understanding, not maths.** The FAISS index stores descriptions of the data (what columns mean, quality
  notes, your business notes). Exact numbers always come from the tools.
- **Per-dataset isolation.** Each file gets an ID from a hash of its contents. Chat history, agent memory, the
  knowledge base and ML results are all stored under that ID.
- **Own FAISS wrapper.** `langchain-community` (the usual home of LangChain's FAISS class) is being sunset, so
  `rag.py` implements a small FAISS vector store on LangChain's official `VectorStore` interface, using `faiss-cpu` directly.
- **Honest ML.** The forecast compares two transparent models (linear trend vs Holt damped-trend smoothing) on a backtest,
  picks the better one, and shows its error. Segment names come from each cluster's RFM averages.

- **Claude specifics.** Current Claude models reject `temperature` and forced tool use, and keep thinking on.
  `llm.py` sends adaptive thinking with an `effort` level, lets LangChain drop the forced tool choice, uses native
  JSON-schema structured output for the executive summary, and turns on server-side refusal fallbacks
  (`fallbacks: "default"`). It also corrects how langchain-anthropic echoes fallback blocks (`from_` → `from`).
  Each provider gets its own memory thread, so switching provider never mixes two models' messages.

## Limitations

- Demo mode understands common question patterns only. Complex or unusual questions need Claude or Gemini.
- Anthropic has no embeddings API, so with Claude alone RAG uses local hashing embeddings (keyword overlap, not
  deep meaning). Add a Google key to get Gemini embeddings.
- The forecast is a trend projection without seasonality. It shows its backtest error, so judge it accordingly.
- Column roles are detected from column names. If yours are unusual (e.g. `amt_x`), rename them or describe them in
  *Business notes*.
- Conversation memory is stored in process memory, so restarting the app clears it.
