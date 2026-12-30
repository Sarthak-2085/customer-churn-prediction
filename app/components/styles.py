"""Premium warm-neutral, deep-charcoal, muted-teal CSS theme for ChurnIQ."""

COLORS = {
    "bg": "#F7F6F2",
    "surface": "#FFFFFF",
    "surface_alt": "#F0EEE8",
    "border": "#E4E0D8",
    "ink": "#1F2421",
    "ink_secondary": "#555E59",
    "ink_muted": "#7A827D",
    "teal": "#1F6E6C",
    "teal_dark": "#165250",
    "teal_soft": "#E6F1F0",
    "sage": "#2E7D6B",
    "sage_soft": "#E7F3EE",
    "amber": "#A96E1E",
    "amber_soft": "#FBF2E1",
    "terracotta": "#B34A3C",
    "terracotta_soft": "#F9E9E6",
    "slate": "#7A8682",
}

CHURNIQ_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {
    --bg: #F7F6F2;
    --surface: #FFFFFF;
    --surface-alt: #F0EEE8;
    --border: #E4E0D8;
    --ink: #1F2421;
    --ink-secondary: #555E59;
    --ink-muted: #7A827D;
    --teal: #1F6E6C;
    --teal-dark: #165250;
    --teal-soft: #E6F1F0;
    --sage: #2E7D6B;
    --sage-soft: #E7F3EE;
    --amber: #A96E1E;
    --amber-soft: #FBF2E1;
    --terracotta: #B34A3C;
    --terracotta-soft: #F9E9E6;
}

/* Global canvas */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--ink);
}

.stApp {
    background-color: var(--bg);
}

/* Tighten top chrome padding nicely */
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #EFECE5;
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

/* Brand block in sidebar */
.brand-wrap {
    padding: 0.25rem 0 1.25rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.15rem;
}

.brand-mark {
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--ink);
}

.brand-dot {
    width: 11px;
    height: 11px;
    border-radius: 3px;
    background: var(--teal);
    display: inline-block;
    box-shadow: 0 0 0 4px var(--teal-soft);
}

.brand-sub {
    margin-top: 0.28rem;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--ink-secondary);
    letter-spacing: 0.01em;
}

/* Radio nav styled cleanly as tabs */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.28rem;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 0.55rem 0.75rem !important;
    transition: all 0.16s ease;
    cursor: pointer;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.55);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"] > div:first-child {
    display: none;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: 0 1px 2px rgba(31, 36, 33, 0.04);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: var(--teal-dark) !important;
    font-weight: 600 !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 0.90rem;
    color: var(--ink-secondary);
    margin: 0;
}

/* Page headers */
.page-header {
    margin-bottom: 1.4rem;
}

.page-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--teal);
    margin-bottom: 0.35rem;
}

.page-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--ink);
    line-height: 1.2;
    margin: 0;
}

.page-subtitle {
    margin-top: 0.4rem;
    font-size: 0.94rem;
    color: var(--ink-secondary);
    max-width: 72ch;
    line-height: 1.5;
}

/* KPI Cards */
.kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(31, 36, 33, 0.03);
    height: 100%;
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--ink-muted);
    letter-spacing: 0.015em;
    margin-bottom: 0.45rem;
}

.kpi-value {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.72rem;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.kpi-meta {
    margin-top: 0.42rem;
    font-size: 0.78rem;
    color: var(--ink-secondary);
}

.kpi-accent-teal { border-top: 3px solid var(--teal); }
.kpi-accent-sage { border-top: 3px solid var(--sage); }
.kpi-accent-terracotta { border-top: 3px solid var(--terracotta); }
.kpi-accent-amber { border-top: 3px solid var(--amber); }

/* Clean content panel */
.panel-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.35rem;
    box-shadow: 0 1px 3px rgba(31, 36, 33, 0.03);
    margin-bottom: 1rem;
}

.panel-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 0.25rem 0;
}

.panel-caption {
    font-size: 0.82rem;
    color: var(--ink-muted);
    margin-bottom: 0.75rem;
}

/* Badges & pills */
.pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
}

.pill-low { background: var(--sage-soft); color: var(--sage); }
.pill-moderate { background: var(--amber-soft); color: var(--amber); }
.pill-high { background: var(--terracotta-soft); color: var(--terracotta); }
.pill-teal { background: var(--teal-soft); color: var(--teal-dark); }

/* Insight list cards */
.insight-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--teal);
    border-radius: 10px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.72rem;
}

.insight-card.warn {
    border-left-color: var(--terracotta);
}

.insight-card.amber {
    border-left-color: var(--amber);
}

.insight-card h4 {
    margin: 0 0 0.25rem 0;
    font-size: 0.94rem;
    font-weight: 600;
    color: var(--ink);
}

.insight-card p {
    margin: 0;
    font-size: 0.85rem;
    color: var(--ink-secondary);
    line-height: 1.48;
}

/* Prediction result hero */
.result-hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 2px 8px rgba(31, 36, 33, 0.04);
    margin-bottom: 1rem;
}

.result-label {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0.35rem 0 0.2rem 0;
}

.result-prob {
    font-size: 0.94rem;
    color: var(--ink-secondary);
}

/* Subtle disclaimer bar */
.disclaimer-box {
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 0.75rem 1rem;
    font-size: 0.80rem;
    color: var(--ink-secondary);
    line-height: 1.45;
    margin-top: 0.75rem;
}

/* Buttons */
.stButton > button[kind="primary"],
.stFormSubmitButton > button {
    background-color: var(--teal) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--teal) !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.25rem !important;
    transition: background-color 0.15s ease;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button:hover {
    background-color: var(--teal-dark) !important;
    border-color: var(--teal-dark) !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--ink-secondary);
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--teal-dark) !important;
    font-weight: 600 !important;
}

/* Hide default Streamlit footer noise */
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }

/* Metric box override if native st.metric used */
div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 1rem;
}

/* Sidebar model card */
.sidebar-status {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.85rem 0.95rem;
    margin-top: 1.25rem;
    font-size: 0.78rem;
    color: var(--ink-secondary);
    line-height: 1.5;
}

.sidebar-status strong {
    color: var(--ink);
}
</style>
"""
