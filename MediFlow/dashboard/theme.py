"""Hospital command-center visual theme (injected CSS)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 20% -10%, #14233f 0%, #0b1220 55%) fixed; color:#e6edf7; }
header[data-testid="stHeader"] { background: transparent; pointer-events: none; }
header[data-testid="stHeader"] * { pointer-events: auto; }
.block-container { padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1500px; }
section[data-testid="stSidebar"] { background:#0a1324; border-right:1px solid #1e2b45; }
section[data-testid="stSidebar"] * { font-size: 0.86rem; }
h1,h2,h3,h4 { color:#e6edf7; letter-spacing:-0.01em; }
hr { border-color:#1e2b45; }

.mf-top { display:flex; align-items:center; justify-content:space-between; gap:18px;
  background:linear-gradient(90deg,#10203a 0%,#0e1a2f 100%); border:1px solid #1e2b45; border-radius:14px;
  padding:14px 20px; margin-bottom:12px; }
.mf-brand { display:flex; align-items:center; gap:14px; }
.mf-logo { width:42px; height:42px; border-radius:11px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#22d3ee,#2563eb); font-weight:800; color:#06101f; font-size:20px; }
.mf-title { font-size:1.35rem; font-weight:700; line-height:1.1; }
.mf-sub { color:#8aa0c4; font-size:0.82rem; margin-top:2px; }
.mf-badges { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
.mf-badge { border:1px solid #2b3c5f; border-radius:999px; padding:5px 12px; font-size:0.78rem; color:#cbd5e1; background:#0c1730; }
.mf-badge.live { border-color:#22c55e; color:#22c55e; }
.mf-badge.paused { border-color:#eab308; color:#eab308; }
.mf-badge.ai { border-color:#22d3ee; color:#22d3ee; }
.mf-clock { font-size:1.55rem; font-weight:700; font-variant-numeric:tabular-nums; color:#f8fafc; }

.mf-strip { display:grid; grid-template-columns:repeat(8,1fr); gap:10px; margin:6px 0 10px; }
.mf-stat { background:#0f1b31; border:1px solid #1e2b45; border-radius:12px; padding:9px 12px; }
.mf-stat .l { color:#8aa0c4; font-size:0.72rem; text-transform:uppercase; letter-spacing:.06em; }
.mf-stat .v { font-size:1.35rem; font-weight:700; font-variant-numeric:tabular-nums; }
.mf-stat .v.red { color:#ef4444; } .mf-stat .v.amber { color:#f59e0b; } .mf-stat .v.green { color:#22c55e; }

.mf-legend { display:flex; gap:10px; flex-wrap:wrap; margin:4px 0 8px; }
.mf-chip { border:1.5px solid; border-radius:999px; padding:3px 11px; font-size:0.78rem; background:#0c1730; }
.mf-chip small { color:#8aa0c4; }

.mf-card { background:#0f1b31; border:1px solid #1e2b45; border-radius:14px; padding:14px 16px; margin-bottom:12px; }
.mf-card h4 { margin:0 0 8px; font-size:0.95rem; color:#cfe0ff; }
.mf-table { width:100%; border-collapse:collapse; font-size:0.84rem; }
.mf-table td { padding:5px 8px; border-bottom:1px solid #1a2845; vertical-align:top; }
.mf-table td.k { color:#8aa0c4; width:28%; white-space:nowrap; }

.mf-alert { border-radius:12px; padding:10px 14px; margin-bottom:9px; border:1px solid; background:#0f1b31; }
.mf-alert.crit { border-color:#ef4444; box-shadow: inset 4px 0 0 #ef4444; }
.mf-alert.warn { border-color:#f59e0b; box-shadow: inset 4px 0 0 #f59e0b; }
.mf-alert-h { font-size:0.74rem; font-weight:700; letter-spacing:.08em; }
.mf-alert.crit .mf-alert-h { color:#ef4444; } .mf-alert.warn .mf-alert-h { color:#f59e0b; }
.mf-tag { margin-left:8px; font-size:0.66rem; border:1px solid #38bdf8; color:#38bdf8; border-radius:6px; padding:0 6px; }
.mf-time { float:right; color:#8aa0c4; font-weight:400; letter-spacing:0; }
.mf-alert-d { font-size:1.05rem; font-weight:700; margin:2px 0; }
.mf-alert-m { font-size:0.85rem; color:#cbd5e1; }
.mf-alert-a { font-size:0.82rem; color:#7dd3fc; margin-top:4px; }
.mf-ok { border:1px solid #166534; background:#0b2418; color:#86efac; border-radius:12px; padding:12px 14px; }

.mf-dec { border-left:3px solid #22d3ee; background:#0d1830; border-radius:8px; padding:8px 12px; margin-bottom:8px; font-size:0.83rem; }
.mf-dec.blocked { border-left-color:#f59e0b; }
.mf-dec b { color:#e6edf7; } .mf-dec .t { color:#8aa0c4; }

.mf-kpis { display:grid; grid-template-columns:repeat(6,1fr); gap:12px; margin:8px 0 14px; }
.mf-kpi { background:#0f1b31; border:1px solid #1e2b45; border-radius:14px; padding:12px 14px; }
.mf-kpi .l { color:#8aa0c4; font-size:0.74rem; text-transform:uppercase; letter-spacing:.05em; min-height:2.1em; }
.mf-kpi .v { font-size:1.45rem; font-weight:800; margin:4px 0; font-variant-numeric:tabular-nums; }
.mf-kpi .s { color:#8aa0c4; font-size:0.72rem; }
.mf-kpi.good { border-color:#166534; } .mf-kpi.good .v { color:#22c55e; }
.mf-kpi.bad  { border-color:#7f1d1d; } .mf-kpi.bad .v { color:#ef4444; }
.mf-kpi.neu .v { color:#e2e8f0; }
.mf-note { border:1px solid #334a75; background:#0c1730; border-radius:12px; padding:10px 14px; font-size:0.84rem; color:#b6c6e3; margin:8px 0; }
.mf-note b { color:#e6edf7; }
div[data-testid="stRadio"] > div { gap: 6px; }
div[data-testid="stRadio"] label { background:#0f1b31; border:1px solid #1e2b45; border-radius:10px; padding:6px 14px; }
.stButton > button { border-radius:10px; font-weight:600; }
</style>
"""
