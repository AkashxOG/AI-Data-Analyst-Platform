"""Custom CSS for the premium dark SaaS look (glassmorphism + gradients)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}
.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, rgba(139,92,246,0.18), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(59,130,246,0.14), transparent 60%),
    linear-gradient(180deg, #070b1a 0%, #0a0f24 100%);
}
.block-container { padding-top: 1.6rem; max-width: 1400px; }
header[data-testid="stHeader"] { background: transparent; }

section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(15,21,48,0.95), rgba(10,14,34,0.98));
  border-right: 1px solid rgba(139,92,246,0.18);
}

/* ---------- Hero ---------- */
.hero { padding: 1.4rem 1.6rem; border-radius: 20px; margin-bottom: 1.2rem;
  background: linear-gradient(135deg, rgba(139,92,246,0.22), rgba(59,130,246,0.14));
  border: 1px solid rgba(167,139,250,0.25); backdrop-filter: blur(14px);
  animation: fadeUp .6s ease both; }
.hero h1 { margin: 0; font-size: 1.9rem; font-weight: 800; letter-spacing: -0.02em;
  background: linear-gradient(90deg, #f5f3ff, #c4b5fd 45%, #93c5fd);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { margin: .35rem 0 0; color: #a5b4fc; font-size: .95rem; }
.pill { display: inline-block; padding: .18rem .7rem; border-radius: 999px; font-size: .75rem; font-weight: 600;
  margin-right: .4rem; border: 1px solid rgba(255,255,255,0.12); }
.pill.ai { background: rgba(34,197,94,0.15); color: #86efac; border-color: rgba(34,197,94,.35); }
.pill.demo { background: rgba(251,191,36,0.13); color: #fcd34d; border-color: rgba(251,191,36,.35); }
.pill.info { background: rgba(59,130,246,0.15); color: #93c5fd; border-color: rgba(59,130,246,.35); }

/* ---------- Glass cards ---------- */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 14px; margin-bottom: 1rem; }
.kpi-grid.compact { grid-template-columns: repeat(auto-fill, minmax(170px, 230px)); }
.kpi { position: relative; overflow: hidden; padding: 1rem 1.1rem; border-radius: 18px;
  background: linear-gradient(160deg, rgba(30,27,75,0.55), rgba(15,23,42,0.55));
  border: 1px solid rgba(148,163,184,0.14); backdrop-filter: blur(12px);
  box-shadow: 0 10px 30px -12px rgba(0,0,0,0.6); transition: transform .25s ease, border-color .25s ease;
  animation: fadeUp .5s ease both; }
.kpi:hover { transform: translateY(-3px); border-color: rgba(139,92,246,0.55); }
.kpi::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px;
  background: linear-gradient(90deg, #8b5cf6, #3b82f6); }
.kpi .label { color: #94a3b8; font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.kpi .value { color: #f8fafc; font-size: 1.65rem; font-weight: 800; margin-top: .25rem; letter-spacing: -0.02em; }
.kpi .delta { font-size: .8rem; font-weight: 600; margin-top: .2rem; }
.delta.up { color: #4ade80; } .delta.down { color: #f87171; } .delta.flat { color: #94a3b8; }

.glass { padding: 1rem 1.2rem; border-radius: 18px; margin-bottom: 1rem;
  background: rgba(15,23,42,0.5); border: 1px solid rgba(148,163,184,0.12); backdrop-filter: blur(12px);
  animation: fadeUp .5s ease both; }
div[data-testid="stPlotlyChart"] { background: rgba(15,23,42,0.45); border: 1px solid rgba(148,163,184,0.12);
  border-radius: 18px; padding: .4rem .6rem; animation: fadeUp .55s ease both; }

.insight { padding: .85rem 1rem; border-radius: 14px; margin-bottom: .6rem; background: rgba(15,23,42,0.55);
  border: 1px solid rgba(148,163,184,0.12); border-left: 4px solid #8b5cf6; animation: fadeUp .5s ease both; }
.insight.positive { border-left-color: #22c55e; } .insight.negative { border-left-color: #f43f5e; }
.insight b { color: #e9d5ff; } .insight span { color: #cbd5e1; font-size: .9rem; }

.section-title { font-size: 1.05rem; font-weight: 700; color: #e2e8f0; margin: .6rem 0 .6rem;
  display: flex; align-items: center; gap: .5rem; }
.section-title::after { content: ""; flex: 1; height: 1px; background: linear-gradient(90deg, rgba(139,92,246,.4), transparent); }

/* ---------- Widgets ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: rgba(15,23,42,0.5); padding: 6px; border-radius: 14px;
  border: 1px solid rgba(148,163,184,0.12); }
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 8px 16px; color: #94a3b8; font-weight: 600; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, rgba(139,92,246,.35), rgba(59,130,246,.25)) !important;
  color: #f8fafc !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

.stButton > button, .stDownloadButton > button { border-radius: 12px; border: 1px solid rgba(139,92,246,.45);
  background: linear-gradient(135deg, rgba(139,92,246,.22), rgba(59,130,246,.18)); color: #ede9fe; font-weight: 600;
  transition: all .2s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #a78bfa; transform: translateY(-1px);
  box-shadow: 0 6px 20px -6px rgba(139,92,246,.6); color: #fff; }

div[data-testid="stChatMessage"] { background: rgba(15,23,42,0.5); border: 1px solid rgba(148,163,184,0.12);
  border-radius: 16px; padding: .8rem 1rem; animation: fadeUp .35s ease both; }
div[data-testid="stMetric"] { background: rgba(15,23,42,0.5); border: 1px solid rgba(148,163,184,0.12);
  border-radius: 14px; padding: .6rem .9rem; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }

@keyframes fadeUp { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

@media (max-width: 768px) {
  .hero h1 { font-size: 1.4rem; }
  .kpi .value { font-size: 1.3rem; }
  .block-container { padding-left: .8rem; padding-right: .8rem; }
}
</style>
"""
