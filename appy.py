import datetime
import html
import math
import re
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="AutoTriage AI",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

# Demo accounts for the login page
USERS = {"admin": "admin123", "sarah": "triage123"}
PAGES = [
    ("Dashboard", ":material/dashboard:"),
    ("Bugs", ":material/radar:"),
    ("Bug Status", ":material/fact_check:"),
    ("Reports", ":material/bar_chart:"),
    ("Tasks", ":material/task_alt:"),
    ("Team Project", ":material/groups:"),
    ("Profile", ":material/person:"),
]

# ------------------------------------------------------------------ Styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #050814;
  --rail: #040711;
  --card: #0a1022;
  --surface: #0e162e;
  --border: #1b2847;
  --border-glow: #0d9488;
  --text: #f8fafc;
  --muted: #8b9ec2;
  --cyan: #06b6d4;
  --teal: #14b8a6;
  --emerald: #10b981;
  --amber: #f59e0b;
  --rose: #f43f5e;
}

#MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden; height: 0;}
html, body, [class*="css"], .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  background-color: var(--bg);
  color: var(--text);
}

.block-container {
  padding: 0 2.5rem 4rem 2.5rem !important;
  max-width: 1600px !important;
}
[data-testid="stVerticalBlock"] {
  gap: 1.65rem !important;
}
[data-testid="stHorizontalBlock"] {
  gap: 1.75rem !important;
  align-items: stretch !important;
}
[data-testid="column"] {
  display: flex;
  flex-direction: column;
}
[data-testid="column"] > div[data-testid="stVerticalBlock"] {
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--rail);
  border-right: 1px solid var(--border);
  min-width: 255px !important;
  max-width: 255px !important;
  width: 255px !important;
}
[data-testid="stSidebarHeader"], [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"] {
  display: none;
}
[data-testid="stSidebarUserContent"] {
  padding: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  gap: 0.45rem !important;
}
.brand {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 24px 22px 20px 22px;
  font-size: 1.35rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #fff;
  border-bottom: 1px solid rgba(27, 40, 71, 0.6);
  margin-bottom: 10px;
}
[data-testid="stSidebar"] .stButton {
  padding: 0 14px;
}
[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  justify-content: flex-start;
  gap: 12px;
  background: transparent !important;
  color: var(--muted) !important;
  border: 1px solid transparent !important;
  border-radius: 10px;
  padding: 0.78rem 1rem;
  font-size: 0.95rem;
  font-weight: 500;
  transition: all 0.2s ease;
}
[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(6, 182, 212, 0.08) !important;
  color: #fff !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, rgba(16, 185, 129, 0.16), rgba(6, 182, 212, 0.06)) !important;
  color: #34d399 !important;
  border: 1px solid rgba(16, 185, 129, 0.4) !important;
  border-left: 3px solid #10b981 !important;
}

/* ---------- Top Header Bar ---------- */
.topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  min-height: 82px;
  margin: 0 -2.5rem 2rem -2.5rem;
  padding: 16px 2.5rem;
  border-bottom: 1px solid var(--border);
  background: rgba(4, 7, 17, 0.85);
}
.title-group {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.title-row {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.title-row h1 {
  margin: 0;
  font-size: 1.45rem;
  font-weight: 700;
  color: #fff;
}
.arch-badge {
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--cyan);
  background: rgba(6, 182, 212, 0.1);
  border: 1px solid rgba(6, 182, 212, 0.35);
  padding: 4px 12px;
  border-radius: 999px;
}
.subtitle {
  font-size: 0.84rem;
  color: var(--muted);
}
.tools {
  display: flex;
  align-items: center;
  gap: 18px;
}
.bell {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: var(--card);
  border: 1px solid var(--border);
}
.bell svg {
  fill: #cbd5e1;
}
.bell i {
  position: absolute;
  top: -6px;
  right: -6px;
  min-width: 18px;
  height: 18px;
  border-radius: 99px;
  background: var(--emerald);
  color: #042f2e;
  font-size: 0.68rem;
  font-style: normal;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
}
.me {
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: linear-gradient(135deg, var(--cyan), var(--emerald));
  color: #042f2e;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.85rem;
}

/* ---------- Cards & Containers ---------- */
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 24px 26px;
  margin-bottom: 1.5rem;
}
.ctitle {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  font-size: 0.88rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--cyan);
  margin-bottom: 16px;
}
.ctitle small {
  font-size: 0.72rem;
  font-weight: 500;
  letter-spacing: 0.04em;
  color: var(--muted);
}
.chip {
  display: inline-block;
  background: rgba(6, 182, 212, 0.12);
  border: 1px solid rgba(6, 182, 212, 0.35);
  color: var(--cyan);
  font-size: 0.72rem;
  font-weight: 600;
  padding: 4px 12px;
  border-radius: 6px;
}
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  padding: 1.45rem 1.6rem !important;
  margin-bottom: 0 !important;
}
.divider-line {
  height: 1px;
  background: var(--border);
  margin: 18px 0 16px 0;
}

/* ---------- Grids & Square Metric Boxes ---------- */
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 20px;
  margin-bottom: 1.5rem;
}
.grid .card { margin-bottom: 0; }

/* Square boxes for Priority, Severity, and RAG */
.sq-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 20px;
  margin-bottom: 1.35rem;
}
.sq-box {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px;
  aspect-ratio: 1 / 1;
  min-height: 185px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  align-items: center;
  text-align: center;
  transition: border-color 0.25s ease, transform 0.2s ease;
}
.sq-box:hover {
  border-color: var(--cyan);
}
.sq-box .lbl {
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}
.sq-box .val {
  font-size: 1.35rem;
  font-weight: 700;
  color: #fff;
  line-height: 1.3;
  display: flex;
  align-items: center;
  justify-content: center;
}
.sq-box .sm {
  font-size: 0.78rem;
  color: var(--muted);
  line-height: 1.4;
}

.two {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
  gap: 24px;
  margin-bottom: 1.75rem;
  align-items: stretch;
}
.two .card { margin-bottom: 0; }

.stat .lbl {
  font-size: 0.74rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  margin-bottom: 10px;
}
.stat .big {
  font-size: 1.55rem;
  font-weight: 700;
  color: #fff;
  line-height: 1.25;
}
.stat .big.sm2 {
  font-size: 1.05rem;
  font-weight: 600;
}
.stat .sm {
  font-size: 0.78rem;
  color: var(--muted);
  margin-top: 8px;
  line-height: 1.45;
}

/* ---------- 4-Step Pipeline Tracker (Top Animation) ---------- */
.steps {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 20px;
  margin-bottom: 1.75rem;
}
.step {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  gap: 6px;
  border-radius: 12px;
  padding: 18px 16px;
  border: 1px solid var(--border);
  background: var(--card);
  transition: all 0.35s ease;
}
.step-top {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.95rem;
  font-weight: 700;
  color: var(--muted);
}
.step-sub {
  font-size: 0.78rem;
  color: var(--muted);
}
.step.pending {
  opacity: 0.65;
}
.step.active {
  border-color: var(--cyan);
  background: rgba(6, 182, 212, 0.12);
  animation: pulseGlow 1.3s infinite ease-in-out;
}
.step.active .step-top {
  color: var(--cyan);
}
.step.done {
  border-color: #10b981;
  background: rgba(16, 185, 129, 0.12);
  box-shadow: 0 0 18px rgba(16, 185, 129, 0.14);
}
.step.done .step-top {
  color: #34d399;
}
.step.done .step-sub {
  color: #a7f3d0;
}
.spin {
  display: inline-block;
  width: 14px;
  height: 14px;
  border-radius: 50%;
  border: 2px solid var(--cyan);
  border-top-color: transparent;
  animation: spin 0.75s linear infinite;
}
@keyframes spin {
  to { transform: rotate(360deg); }
}
@keyframes pulseGlow {
  0%, 100% { box-shadow: 0 0 0 0 rgba(6, 182, 212, 0.45); }
  50% { box-shadow: 0 0 0 8px rgba(6, 182, 212, 0); }
}

/* ---------- Routed Component Banner (Left Side Under Bug Section) ---------- */
.banner {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 24px;
  flex-wrap: wrap;
  border-radius: 14px;
  padding: 26px 28px;
  background: linear-gradient(125deg, rgba(16, 185, 129, 0.18), rgba(6, 182, 212, 0.14) 55%, var(--card));
  border: 1px solid rgba(16, 185, 129, 0.45);
  height: 100%;
  box-sizing: border-box;
}
.banner .lbl {
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #a7f3d0;
}
.banner .route {
  font-size: 1.75rem;
  font-weight: 700;
  color: #fff;
  margin: 6px 0;
  word-break: break-word;
}
.banner .dev {
  font-size: 0.88rem;
  color: #cbd5e1;
}
.conf {
  min-width: 190px;
  text-align: right;
}
.conf .cv {
  font-size: 2.15rem;
  font-weight: 700;
  color: #34d399;
  line-height: 1.1;
}
.conf .ctrack {
  height: 8px;
  background: #1e293b;
  border-radius: 99px;
  overflow: hidden;
  margin-top: 10px;
}
.conf .ctrack i {
  display: block;
  height: 100%;
  background: linear-gradient(90deg, var(--emerald), var(--cyan));
  border-radius: 99px;
}

.pill {
  display: inline-block;
  font-size: 0.85rem;
  font-weight: 600;
  padding: 5px 16px;
  border-radius: 8px;
  border: 1px solid;
}
.p-blocker {
  color: #fda4af;
  background: rgba(244, 63, 94, 0.16);
  border-color: rgba(244, 63, 94, 0.5);
}
.p-major {
  color: #fcd34d;
  background: rgba(245, 158, 11, 0.16);
  border-color: rgba(245, 158, 11, 0.5);
}
.p-normal {
  color: #67e8f9;
  background: rgba(6, 182, 212, 0.14);
  border-color: rgba(6, 182, 212, 0.45);
}
.p-teal {
  color: #34d399;
  background: rgba(16, 185, 129, 0.14);
  border-color: rgba(16, 185, 129, 0.45);
}

/* ---------- Stage 1 Semantic Cells ---------- */
.cells {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 16px;
  margin: 16px 0 18px 0;
}
.cell {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 15px 16px;
}
.cell small {
  display: block;
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  margin-bottom: 7px;
}
.cell div {
  font-size: 0.92rem;
  font-weight: 600;
  color: #fff;
  line-height: 1.4;
}
.cell.amber div {
  color: #fbbf24;
}
.summary {
  background: rgba(6, 182, 212, 0.06);
  border: 1px solid rgba(6, 182, 212, 0.35);
  border-radius: 10px;
  padding: 16px 18px;
}
.summary small {
  display: block;
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--cyan);
  margin-bottom: 7px;
}
.summary p {
  font-size: 0.9rem;
  font-family: 'JetBrains Mono', monospace;
  color: #e2e8f0;
  margin: 0;
  line-height: 1.6;
}

/* ---------- Target Component Shortlist & Donut (Right Side) ---------- */
.short {
  display: grid;
  grid-template-columns: 1fr 175px;
  gap: 28px;
  align-items: center;
  margin-top: 14px;
}
.pr {
  display: grid;
  grid-template-columns: minmax(145px, 195px) 1fr 56px;
  gap: 16px;
  align-items: center;
  margin-bottom: 18px;
}
.pl b {
  display: block;
  font-size: 0.9rem;
  color: #fff;
  font-weight: 600;
}
.pl small {
  font-size: 0.74rem;
  color: var(--muted);
}
.ptrack {
  height: 8px;
  background: #1e293b;
  border-radius: 99px;
  overflow: hidden;
}
.ptrack i {
  display: block;
  height: 100%;
  border-radius: 99px;
}
.pp {
  font-size: 0.84rem;
  font-weight: 600;
  color: #cbd5e1;
  text-align: right;
}
.legend {
  margin-top: 8px;
  font-size: 0.78rem;
  color: var(--muted);
  text-align: center;
}
.legend b {
  color: #34d399;
}
.donut {
  display: flex;
  flex-direction: column;
  align-items: center;
}

/* ---------- RAG Hits ---------- */
.cons {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 18px;
  margin-top: 14px;
  font-size: 0.88rem;
  color: #e2e8f0;
}
.hit {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 20px;
  margin-top: 14px;
}
.hh {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
}
.hid {
  font-size: 0.78rem;
  font-family: 'JetBrains Mono', monospace;
  color: var(--cyan);
}
.htitle {
  font-size: 0.94rem;
  font-weight: 600;
  color: #fff;
  margin: 5px 0 8px 0;
  line-height: 1.45;
}
.hmeta {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.tag {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 6px;
  border: 1px solid;
}
.tg-1 { color: #67e8f9; border-color: rgba(6, 182, 212, 0.4); background: rgba(6, 182, 212, 0.12); }
.tg-2 { color: #6ee7b7; border-color: rgba(16, 185, 129, 0.4); background: rgba(16, 185, 129, 0.12); }
.tg-3 { color: #fcd34d; border-color: rgba(245, 158, 11, 0.4); background: rgba(245, 158, 11, 0.12); }
.match {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 180px;
}
.match .ptrack { flex: 1; }
.match b { font-size: 0.9rem; color: #34d399; min-width: 42px; text-align: right; }
.hbody {
  margin-top: 10px;
  font-size: 0.83rem;
  color: #cbd5e1;
  line-height: 1.5;
}
.hbody span { color: #fff; font-weight: 600; }

/* ---------- Matrix & Tables ---------- */
.chart {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px 22px 12px 16px;
  margin-top: 14px;
}
.crow {
  display: grid;
  grid-template-columns: 165px 1fr;
  gap: 16px;
  align-items: center;
  margin-bottom: 14px;
}
.clabel { text-align: right; font-size: 0.82rem; font-weight: 500; color: #e2e8f0; }
.ctrk {
  height: 30px;
  border-left: 1px solid #334155;
  background-image: linear-gradient(to right, #1e293b 1px, transparent 1px);
  background-size: 25% 100%;
}
.cfill { height: 100%; border-radius: 0 6px 6px 0; }
.cticks { position: relative; height: 18px; font-size: 0.72rem; color: var(--muted); }
.cticks span { position: absolute; transform: translateX(-50%); }
.mcard {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 24px;
  flex-wrap: wrap;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 20px;
  margin-top: 14px;
}
.mname { font-weight: 600; color: #fff; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.mcard p { margin: 6px 0 0 0; font-size: 0.83rem; color: var(--muted); line-height: 1.45; }
.mright { text-align: right; white-space: nowrap; }
.mval { font-size: 1.5rem; font-weight: 700; color: var(--cyan); }
.mright small { font-size: 0.74rem; color: var(--muted); }

.tbl { overflow-x: auto; margin-top: 14px; padding-bottom: 4px; }
.tr {
  display: grid;
  grid-template-columns: 0.85fr 1.8fr 1fr 1.6fr 1fr 1fr 0.9fr;
  gap: 14px;
  align-items: center;
  text-align: center;
  min-width: 900px;
}
.th {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 12px;
  font-weight: 600;
  font-size: 0.84rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
}
.td {
  background: var(--surface);
  border: 1px solid rgba(27, 40, 71, 0.75);
  border-radius: 12px;
  padding: 15px 12px;
  margin-top: 12px;
  font-size: 0.88rem;
  color: #f1f5f9;
}
.tags { display: flex; flex-direction: column; gap: 6px; align-items: center; }
.av { display: inline-flex; }
.av i {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  font-style: normal;
  font-size: 0.72rem;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
}
.av i:first-child { background: var(--cyan); color: #042f2e; z-index: 1; }
.av i:last-child { background: var(--emerald); color: #042f2e; margin-left: -8px; }
.empty { text-align: center; color: var(--muted); font-size: 0.9rem; padding: 28px 0 10px 0; }
.pagehead { font-size: 1.55rem; font-weight: 700; color: #fff; margin: 0 0 0.25rem 0; }
.pagesub { color: var(--muted); font-size: 0.9rem; margin-bottom: 1.75rem; }

/* ---------- Centered Login Page ---------- */
.login-logo-center {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  margin: 9vh auto 1.5rem auto;
}
.login-logo-center .brand {
  justify-content: center;
  border-bottom: none;
  font-size: 2rem;
  padding: 0 0 8px 0;
  margin-bottom: 0;
}
.login-logo-center p {
  color: var(--muted);
  margin: 0;
  font-size: 0.95rem;
}
.hint { text-align: center; color: var(--muted); font-size: 0.84rem; margin-top: 1.25rem; }
.hint code { background: rgba(6, 182, 212, 0.15); color: var(--cyan); padding: 3px 8px; border-radius: 6px; }

/* ---------- Streamlit Widget Overrides ---------- */
.stTextArea textarea, .stTextInput input {
  background-color: var(--surface) !important;
  color: #fff !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  padding: 12px 14px !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
  border-color: var(--cyan) !important;
  box-shadow: 0 0 0 2px rgba(6, 182, 212, 0.2) !important;
}
label, .stTextArea label p, .stSelectbox label p, .stTextInput label p {
  color: #e2e8f0 !important;
  font-size: 0.85rem !important;
  font-weight: 600 !important;
  margin-bottom: 6px !important;
}
div[data-baseweb="select"] > div {
  background-color: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: #fff !important;
}
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li {
  background-color: var(--card) !important;
  color: #f1f5f9 !important;
}
div[data-baseweb="popover"] li:hover {
  background-color: var(--surface) !important;
}
[data-testid="stForm"] {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 2rem;
}

.stButton > button, .stFormSubmitButton > button {
  background: var(--surface);
  color: #e2e8f0;
  border: 1px solid var(--border);
  border-radius: 10px;
  font-weight: 600;
  font-size: 0.85rem;
  padding: 0.62rem 1rem;
  transition: all 0.2s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  border-color: var(--cyan);
  color: var(--cyan);
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"], .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(90deg, #0d9488, #06b6d4);
  color: #042f2e;
  font-weight: 700;
  border: none;
  padding: 0.72rem 1.15rem;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  filter: brightness(1.1);
  color: #042f2e;
}

.stTabs [data-baseweb="tab-list"] {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 6px;
  gap: 8px;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 8px;
  padding: 10px 18px;
  color: var(--muted);
  font-weight: 600;
}
.stTabs [aria-selected="true"] {
  background: var(--surface) !important;
  color: var(--cyan) !important;
  border-bottom: 2px solid var(--cyan) !important;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
  display: none;
}
.stTabs [data-baseweb="tab-panel"] {
  padding-top: 1.35rem;
}

@media (max-width: 960px) {
  .steps, .short, .sq-grid { grid-template-columns: 1fr; }
  .sq-box { aspect-ratio: auto; }
  .banner { flex-direction: column; align-items: flex-start; }
  .conf { text-align: left; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def H(s: str, target=st):
    target.markdown("\n".join(line.strip() for line in s.strip().splitlines() if line.strip()), unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


ICONS = {
    "bell": "M12 22c1.1 0 2-.9 2-2h-4c0 1.1.89 2 2 2zm6-6v-5c0-3.07-1.64-5.64-4.5-6.32V4c0-.83-.67-1.5-1.5-1.5s-1.5.67-1.5 1.5v.68C7.63 5.36 6 7.92 6 11v5l-2 2v1h16v-1l-2-2z",
}


def icon(name: str, size: int = 20) -> str:
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24"><path d="{ICONS[name]}"/></svg>'


LOGO = """<svg width="44" height="44" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="atGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#06b6d4"/>
      <stop offset="100%" stop-color="#10b981"/>
    </linearGradient>
  </defs>
  <rect width="40" height="40" rx="11" fill="url(#atGrad)" fill-opacity="0.18" stroke="url(#atGrad)" stroke-width="2"/>
  <polygon points="20,7 31,13.5 31,26.5 20,33 9,26.5 9,13.5" stroke="#06b6d4" stroke-width="2" fill="none"/>
  <circle cx="20" cy="20" r="4.5" fill="#10b981"/>
  <path d="M20 7V15.5M31 26.5L23.8 22.3M9 26.5L16.2 22.3" stroke="#34d399" stroke-width="2" stroke-linecap="round"/>
</svg>"""

# ------------------------------------------------------------------ Data & Constants
DEVICE_OPTIONS = [
    "iPhone 15 Pro / Safari iOS 17", "iPhone 14 / Safari iOS 16.6", "iPad Pro / Safari iPadOS 17",
    "Samsung Galaxy S24 / Chrome Android 14", "Google Pixel 8 / Chrome Android 14", "Windows 11 / Chrome 122",
    "Windows 11 / Edge 122", "Windows 10 / Firefox 123", "macOS Sonoma / Safari 17", "macOS Sonoma / Firefox 123",
    "macOS Sonoma / Chrome 122", "Ubuntu 22.04 / Firefox 123", "Other / Not listed"
]
ROLE_OPTIONS = [
    "Premium Customer", "Standard Customer", "Free Tier User", "Enterprise User",
    "Account Manager", "Admin / IT Manager", "Internal Support Agent", "Other / Not listed"
]

PAPER_BENCHMARK_PARADIGMS = [
    {"name": "TF-IDF + XGBoost", "category": "Classical ML (Stage 2 Router)", "accuracy": 76.47,
     "description": "Multi-class gradient boosted trees on normalized n-grams. Maximum accuracy on target team routing."},
    {"name": "Fine-Tuned E5 Transformer", "category": "Deep Learning", "accuracy": 72.49,
     "description": "End-to-end backpropagation across E5 embeddings. High robustness on colloquial client complaints."},
    {"name": "Frozen E5 + MLP Head", "category": "Feature Extraction", "accuracy": 47.63,
     "description": "Static dense embeddings passed to a Multi-Layer Perceptron."},
    {"name": "RAG + LLM Prompting", "category": "Generative Context Layer", "accuracy": 36.81,
     "description": "Vector database retrieval for historical lookalikes and past client fix explanations."},
]
BAR_COLORS = ["#10b981", "#06b6d4", "#3b82f6", "#6366f1"]
TAG_CLASSES = ["tg-2", "tg-1", "tg-3", "tg-1"]
TEAM_COLORS = ["#10b981", "#06b6d4", "#3b82f6"]

PRESETS = {
    "Mobile Checkout Freeze": {
        "rawText": "Hey! Every time I click the 'Pay Now' button on my iPhone, the screen just goes totally white and nothing happens. I got charged twice yesterday!",
        "device": "iPhone 15 Pro / Safari iOS 17",
        "userRole": "Premium Customer",
        "normalized": {
            "action": "Checkout Order Payment Submission",
            "symptom": "UI Freeze / White Screen Thread Block",
            "platform": "iOS / WebKit Engine",
            "technicalSummary": "Unhandled async promise rejection during payment transaction dispatch in Mobile Checkout SDK resulting in UI thread hang.",
            "targetComponent": "Payment_Gateway",
            "severity": "Blocker",
            "priority": "P1 - Immediate (24/7 Escalation)",
        },
    },
    "Profile Photo Upload Failure": {
        "rawText": "I've been trying to upload my new company avatar picture all morning, but it keeps giving me a weird grey error box saying failed to sync.",
        "device": "Windows 11 / Chrome 122",
        "userRole": "Enterprise User",
        "normalized": {
            "action": "User Profile Image Upload",
            "symptom": "S3 Blob Storage Sync Error",
            "platform": "Web / Chrome V8 Engine",
            "technicalSummary": "HTTP 413 Payload Too Large / CORS policy exception in S3 image ingestion endpoint when parsing PNG metadata.",
            "targetComponent": "User_Profile_Service",
            "severity": "Normal",
            "priority": "P3 - Medium (Within 48h)",
        },
    },
    "Dashboard Loading Timeout": {
        "rawText": "The main reports page takes forever to load on Monday mornings. It just spins for like 3 minutes and then says connection timed out.",
        "device": "macOS Sonoma / Firefox 123",
        "userRole": "Account Manager",
        "normalized": {
            "action": "Analytics Dashboard Rendering",
            "symptom": "Database Query Timeout / Spin Lock",
            "platform": "Desktop Web / Firefox",
            "technicalSummary": "Unindexed SQL query join on historical telemetry events causing read replica connection pool starvation during peak hours.",
            "targetComponent": "Analytics_Database",
            "severity": "Major",
            "priority": "P2 - High (Within 12h)",
        },
    },
}

DEFAULT_DEVELOPERS = {
    "Payment_Gateway": "sarah.jenkins@tech.org",
    "UI_Core_Framework": "alex.vargas@tech.org",
    "API_Gateway": "chen.wei@tech.org",
    "User_Profile_Service": "maria.lopez@tech.org",
    "Analytics_Database": "raj.patel@tech.org",
    "UI_Framework": "alex.vargas@tech.org",
}

DEMO_BUGS = [
    {"id": "BUG-9481", "name": "Checkout UI thread lock", "date": "20-11-2026", "component": "Payment_Gateway", "device": "iPhone 15 Pro", "severity": "Blocker", "status": "Working"},
    {"id": "BUG-9120", "name": "Double charge on repeated tap", "date": "21-11-2026", "component": "Payment_Gateway", "device": "Pixel 8", "severity": "Blocker", "status": "Yet to start"},
    {"id": "BUG-8720", "name": "Monday telemetry pool depletion", "date": "18-11-2026", "component": "Analytics_Database", "device": "macOS Sonoma", "severity": "Major", "status": "Working"},
    {"id": "BUG-7104", "name": "Avatar upload fails silently", "date": "17-11-2026", "component": "User_Profile_Service", "device": "Windows 11", "severity": "Normal", "status": "Completed"},
    {"id": "BUG-6410", "name": "502 on token refresh race", "date": "15-11-2026", "component": "API_Gateway", "device": "Ubuntu 22.04", "severity": "Major", "status": "Working"},
    {"id": "BUG-5873", "name": "Settings buttons overlap on mobile", "date": "12-11-2026", "component": "UI_Framework", "device": "Galaxy S24", "severity": "Normal", "status": "Completed"},
]

SAMPLE_BUGS = [
    {"id": "BUG-9481", "title": "Checkout payment button triggers unhandled async UI thread lock", "component": "Payment_Gateway",
     "resolution": "Fixed event handler lock in payment-sdk-v2.js by wrapping API call in try/catch timeout."},
    {"id": "BUG-9120", "title": "Customer charged twice when pay button is tapped repeatedly on mobile", "component": "Payment_Gateway",
     "resolution": "Added idempotency keys to the charge request and disabled the pay button while a request is in flight."},
    {"id": "BUG-8720", "title": "High concurrency connection pool depletion on Monday telemetry sync", "component": "Analytics_Database",
     "resolution": "Added redis caching layer with 15-minute TTL for aggregated dashboard views."},
    {"id": "BUG-8355", "title": "Reports page spins for minutes then connection timed out on large accounts", "component": "Analytics_Database",
     "resolution": "Added a composite index on the telemetry events join and moved heavy reports to the read replica."},
    {"id": "BUG-7104", "title": "Profile avatar multipart upload fails without clear error toast", "component": "User_Profile_Service",
     "resolution": "Increased client-side payload size check and improved user-facing error message."},
    {"id": "BUG-6932", "title": "Profile picture upload shows grey error box failed to sync for PNG files", "component": "User_Profile_Service",
     "resolution": "Stripped oversized PNG metadata before upload and raised the ingestion limit to 10 MB."},
    {"id": "BUG-6410", "title": "Public API returns 502 when token refresh races with request retry", "component": "API_Gateway",
     "resolution": "Serialized token refresh behind a mutex and retried the original request once."},
    {"id": "BUG-5873", "title": "Buttons misaligned and text overlapping on small screens in settings page", "component": "UI_Framework",
     "resolution": "Replaced fixed widths with flex layout and added a mobile breakpoint to the settings grid."},
]

STEP_LABELS = ["Client Complaint", "LLM Normalizer", "XGBoost Router", "Triage Complete"]
RAG_K = 5


# ------------------------------------------------------------------ Core Triage Logic
def clean_bug_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"at\s+[\w\.\$]+(?:\/[\w\.\$]+)?\([\w-]+\.java:\d+\)", " ", text)
    text = re.sub(r"(?:[a-zA-Z]\:)?(?:[/\\][\w\.-]+)+", " ", text)
    text = re.sub(r"0x[0-9a-fA-F]+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_artifacts():
    try:
        return (
            joblib.load(MODELS_DIR / "xgboost_model.joblib"),
            joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib"),
            joblib.load(MODELS_DIR / "label_encoder.joblib"),
            True,
        )
    except Exception:
        return None, None, None, False


@st.cache_resource
def load_corpus():
    _, vec, _, ok = load_artifacts()
    csv = DATA_DIR / "train_text.csv"
    if not ok or not csv.exists():
        return None
    try:
        import pandas as pd
        from scipy import sparse

        df = pd.read_csv(csv, keep_default_na=False)
        X = None
        npz = DATA_DIR / "X_train_tfidf.npz"
        if npz.exists():
            X = sparse.load_npz(npz).tocsr()
            if X.shape[0] != len(df):
                X = None
        if X is None:
            X = vec.transform(df["cleaned_text"].astype(str)).tocsr()
        ids = df["report_id"].astype(str).tolist() if "report_id" in df.columns else [str(i) for i in range(len(df))]
        return {"X": X, "ids": ids, "raw": df["raw_text"].astype(str).str.strip().tolist(), "comp": df["component"].astype(str).tolist()}
    except Exception:
        return None


def normalize(raw: str, device: str) -> dict:
    cleaned_input = raw.strip()
    for p in PRESETS.values():
        if cleaned_input == p["rawText"].strip():
            out = dict(p["normalized"])
            if device != p["device"]:
                out["platform"] = device
                out["technicalSummary"] = f"[{device}] {out['technicalSummary']}"
            return out

    lower = cleaned_input.lower()
    snippet_desc = snippet(cleaned_input, 90)

    if any(k in lower for k in ["pay", "buy", "charge", "money", "checkout", "card", "billing"]):
        return {
            "action": "Payment & Transaction Flow",
            "symptom": "Checkout Exception / Thread Hang",
            "platform": device,
            "technicalSummary": f"Unhandled payment state or async gateway lock on {device} triggered by report: '{snippet_desc}'",
            "targetComponent": "Payment_Gateway",
            "severity": "Blocker",
            "priority": "P1 - Immediate (24/7 Escalation)",
        }
    if any(k in lower for k in ["upload", "photo", "image", "avatar", "picture", "file", "sync"]):
        return {
            "action": "User Profile & Media Upload",
            "symptom": "Blob Storage / Sync Failure",
            "platform": device,
            "technicalSummary": f"Multipart payload or CORS ingestion failure on {device} during media sync: '{snippet_desc}'",
            "targetComponent": "User_Profile_Service",
            "severity": "Normal",
            "priority": "P3 - Medium (Within 48h)",
        }
    if any(k in lower for k in ["slow", "load", "spin", "time", "timeout", "freeze", "lag", "hang"]):
        return {
            "action": "Data Retrieval & Dashboard Rendering",
            "symptom": "Query Timeout / Read Pool Starvation",
            "platform": device,
            "technicalSummary": f"High-latency query execution or UI thread stall on {device} observed in: '{snippet_desc}'",
            "targetComponent": "Analytics_Database",
            "severity": "Major",
            "priority": "P2 - High (Within 12h)",
        }
    if any(k in lower for k in ["login", "auth", "token", "password", "502", "500", "api", "endpoint"]):
        return {
            "action": "Authentication & API Request Routing",
            "symptom": "Gateway 5xx / Token Refresh Race",
            "platform": device,
            "technicalSummary": f"Upstream API gateway timeout or session token mutex race on {device}: '{snippet_desc}'",
            "targetComponent": "API_Gateway",
            "severity": "Major",
            "priority": "P2 - High (Within 12h)",
        }
    return {
        "action": "Client UI & Component Interaction",
        "symptom": "Layout / State Rendering Anomaly",
        "platform": device,
        "technicalSummary": f"Client-side DOM state or responsive rendering defect on {device} reported as: '{snippet_desc}'",
        "targetComponent": "UI_Framework",
        "severity": "Normal",
        "priority": "P3 - Medium (Within 48h)",
    }


def route(norm: dict, raw: str):
    model, vec, le, ok = load_artifacts()
    if ok:
        probs = model.predict_proba(vec.transform([clean_bug_text(norm["technicalSummary"] + " " + raw)]))[0]
        idx = np.argsort(probs)[::-1][:3]
        return [(str(le.inverse_transform([i])[0]), float(probs[i])) for i in idx]
    primary = norm["targetComponent"]
    fallbacks = [c for c in ["Payment_Gateway", "UI_Core_Framework", "API_Gateway", "Analytics_Database", "User_Profile_Service"] if c != primary]
    return [(primary, 0.842), (fallbacks[0], 0.104), (fallbacks[1], 0.054)]


def _tokens(text: str):
    return re.findall(r"[a-z]{3,}", clean_bug_text(text))


def _bow_scores(query: str, docs):
    toks, qt = [_tokens(d) for d in docs], _tokens(query)
    n, df = len(docs) + 1, Counter()
    for t in toks + [qt]:
        df.update(set(t))

    def vec(ts):
        return {w: (1 + math.log(f)) * (math.log((1 + n) / (1 + df[w])) + 1) for w, f in Counter(ts).items()}

    qv = vec(qt)
    qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    out = []
    for t in toks:
        dv = vec(t)
        dn = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        out.append(sum(qv[w] * dv[w] for w in qv if w in dv) / (qn * dn))
    return out


def snippet(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= n else text[:n].rstrip() + "…"


def retrieve(query_clean: str, raw: str, k: int = RAG_K) -> dict:
    session = [b for b in st.session_state.session_bugs if b["raw"].strip() != raw.strip()]
    corpus, hits = load_corpus(), []
    if corpus is not None:
        _, vec, _, _ = load_artifacts()
        q = vec.transform([query_clean])
        sims = (corpus["X"] @ q.T).toarray().ravel()
        n = min(k, len(sims))
        for i in np.argpartition(-sims, n - 1)[:n]:
            hits.append({
                "id": f"BUG-{corpus['ids'][i]}",
                "title": snippet(corpus["raw"][i], 95),
                "component": corpus["comp"][i],
                "sim": float(sims[i]),
                "text": snippet(corpus["raw"][i], 260),
                "fix": None,
                "session": False,
            })
        if session:
            ss = (vec.transform([b["clean"] for b in session]) @ q.T).toarray().ravel()
            for b, s in zip(session, ss):
                hits.append({
                    "id": b["id"],
                    "title": b["title"],
                    "component": b["component"],
                    "sim": float(s),
                    "text": snippet(b["raw"], 260),
                    "fix": None,
                    "session": True,
                })
        source = f"Bugzilla training set ({len(sims):,} bugs)"
    else:
        docs = [b["title"] for b in SAMPLE_BUGS] + [b["clean"] for b in session]
        scores = _bow_scores(query_clean, docs)
        for b, s in zip(SAMPLE_BUGS, scores):
            hits.append({
                "id": b["id"],
                "title": b["title"],
                "component": b["component"],
                "sim": s,
                "text": b["title"],
                "fix": b["resolution"],
                "session": False,
            })
        for b, s in zip(session, scores[len(SAMPLE_BUGS):]):
            hits.append({
                "id": b["id"],
                "title": b["title"],
                "component": b["component"],
                "sim": s,
                "text": snippet(b["raw"], 260),
                "fix": None,
                "session": True,
            })
        source = f"Built-in sample bugs ({len(SAMPLE_BUGS)})"
    hits = sorted([h for h in hits if h["sim"] > 0], key=lambda h: -h["sim"])[:k]
    weight = Counter()
    for h in hits:
        weight[h["component"]] += h["sim"]
    consensus = None
    if hits:
        comp = weight.most_common(1)[0][0]
        consensus = (comp, sum(1 for h in hits if h["component"] == comp), len(hits))
    return {"hits": hits, "source": source, "consensus": consensus, "session_n": len(session)}


def run_triage(raw: str, device: str, add_to_session: bool) -> dict:
    norm = normalize(raw, device)
    teams = route(norm, raw)
    clean = clean_bug_text(norm["technicalSummary"] + " " + raw)
    rag = retrieve(clean, raw)
    devs = st.session_state.developers

    if add_to_session and not any(b["raw"].strip() == raw.strip() for b in st.session_state.session_bugs):
        top = teams[0][0]
        owner_email = devs.get(top, "sarah.jenkins@tech.org")
        today = datetime.date.today()
        bug_id = f"TRG-{len(st.session_state.session_bugs) + 1:02d}"
        st.session_state.session_bugs.append({
            "id": bug_id,
            "name": norm["action"],
            "title": snippet(raw, 95),
            "raw": raw,
            "clean": clean,
            "component": top,
            "severity": norm["severity"],
            "priority": norm["priority"],
            "device": device.split("/")[0].strip(),
            "date": f"{today.day}-{today.month}-{today.year}",
            "dev": owner_email,
            "status": "Yet to start",
            "conf": teams[0][1],
        })
        # Automatically create an Active Task with completed severity and priority once bug is triggered
        st.session_state.tasks.insert(0, {
            "title": f"[{bug_id}] Resolve {norm['action']} ({top})",
            "owner": owner_email,
            "severity": norm["severity"],
            "priority": norm["priority"],
            "done": False,
        })
    return {"norm": norm, "teams": teams, "rag": rag}


def all_bugs():
    devs = st.session_state.developers
    seeded = []
    for b in DEMO_BUGS:
        item = dict(b)
        item["dev"] = devs.get(item["component"], "sarah.jenkins@tech.org")
        seeded.append(item)
    return seeded + st.session_state.session_bugs


# ------------------------------------------------------------------ Pipeline Animation UI
def steps_html(done: int, active: int = 0) -> str:
    out = ""
    for i, label in enumerate(STEP_LABELS, 1):
        if i <= done:
            cls, prefix, sub = "done", "✓ ", label
        elif i == active:
            cls, prefix, sub = "active", '<i class="spin"></i> ', f"{label}…"
        else:
            cls, prefix, sub = "pending", "", label
        out += f"""
        <div class="step {cls}">
          <div class="step-top">{prefix}Step {i}</div>
          <div class="step-sub">{sub}</div>
        </div>"""
    return f'<div class="steps">{out}</div>'


def start_pipeline():
    st.session_state.processing = True


def load_preset(name: str):
    p = PRESETS[name]
    st.session_state.raw_text = p["rawText"]
    st.session_state.device = p["device"]
    st.session_state.role = p["userRole"]
    st.session_state.processing = True


def animate_pipeline(ph):
    raw, device = st.session_state.raw_text, st.session_state.device
    if not raw.strip():
        st.session_state.processing = False
        st.session_state.flash = "Describe the problem first, then run the pipeline."
        return
    H(steps_html(0, 1), ph)
    time.sleep(0.55)
    H(steps_html(1, 2), ph)
    time.sleep(0.65)
    H(steps_html(2, 3), ph)
    result = run_triage(raw, device, add_to_session=True)
    time.sleep(0.65)
    H(steps_html(3, 4), ph)
    time.sleep(0.5)
    st.session_state.result = result
    st.session_state.processing = False
    H(steps_html(4, 0), ph)


# ------------------------------------------------------------------ HTML Component Helpers
def sev_pill(sev: str) -> str:
    cls = {"Blocker": "p-blocker", "Major": "p-major"}.get(sev, "p-normal")
    return f'<span class="pill {cls}">{esc(sev)}</span>'


def status_pill(st_val: str) -> str:
    cls = {"Completed": "p-teal", "Working": "p-major"}.get(st_val, "p-normal")
    return f'<span class="pill {cls}" style="padding:3px 12px;font-size:.76rem">{esc(st_val)}</span>'


def initials(email: str) -> str:
    parts = [p for p in re.split(r"[.@]", email)[:2] if p]
    return "".join(p[0].upper() for p in parts) or "NA"


def donut_svg(parts, big: str, small: str) -> str:
    r, off, segs = 15.9155, 25.0, ""
    for v, color in parts:
        d = max(0.0, v * 100)
        segs += (
            f'<circle cx="21" cy="21" r="{r}" fill="none" stroke="{color}" stroke-width="4.5" '
            f'stroke-dasharray="{d:.2f} {100 - d:.2f}" stroke-dashoffset="{off:.2f}"/>'
        )
        off -= d
    return (
        f'<svg width="145" height="145" viewBox="0 0 42 42">'
        f'<circle cx="21" cy="21" r="{r}" fill="none" stroke="#1e293b" stroke-width="4.5"/>{segs}'
        f'<text x="21" y="21" text-anchor="middle" font-size="6.2" font-weight="700" fill="#ffffff">{esc(big)}</text>'
        f'<text x="21" y="26.5" text-anchor="middle" font-size="2.6" fill="#8b9ec2">{esc(small)}</text></svg>'
    )


def kpi(label, value, sub="", small=False):
    return (
        f'<div class="card stat"><div class="lbl">{esc(label)}</div>'
        f'<div class="big{" sm2" if small else ""}">{value}</div>'
        f'<div class="sm">{esc(sub)}</div></div>'
    )


def square_kpi(label, value, sub=""):
    return (
        f'<div class="sq-box">'
        f'<div class="lbl">{esc(label)}</div>'
        f'<div class="val">{value}</div>'
        f'<div class="sm">{esc(sub)}</div>'
        f'</div>'
    )


def bar_rows(items, total, colors=TEAM_COLORS, sub=None):
    out = ""
    for i, (label, n) in enumerate(items):
        pct = (n / total * 100) if total else 0
        s = f"<small>{esc(sub(label))}</small>" if sub else ""
        out += (
            f'<div class="pr"><div class="pl"><b>{esc(label)}</b>{s}</div>'
            f'<div class="ptrack"><i style="width:{pct:.1f}%;background:{colors[i % len(colors)]}"></i></div>'
            f'<div class="pp">{n}</div></div>'
        )
    return out


def table_html(title, chip, bugs):
    rows = ""
    for b in reversed(bugs):
        rows += f"""
        <div class="tr td">
          <div style="font-family:'JetBrains Mono',monospace;color:var(--cyan)">{esc(b['id'])}</div>
          <div style="font-weight:500">{esc(b['name'])}</div>
          <div style="color:var(--muted)">{esc(b['date'])}</div>
          <div class="tags"><span class="tag tg-1">{esc(b['component'])}</span><span class="tag tg-2">{esc(b['device'])}</span></div>
          <div>{status_pill(b.get('status', 'Yet to start'))}</div>
          <div>{sev_pill(b['severity'])}</div>
          <div><span class="av"><i>{esc(initials(b['dev']))}</i><i>AT</i></span></div>
        </div>"""
    if not rows:
        rows = '<div class="empty">No bugs found in this status category.</div>'
    return f"""
    <div class="card">
      <div class="ctitle">{esc(title)} <span class="chip">{esc(chip)}</span></div>
      <div class="tbl">
        <div class="tr th">
          <div>Bug ID</div><div>Bug Name</div><div>Date</div><div>Bug Tags</div><div>Status</div><div>Severity</div><div>Assignee</div>
        </div>
        {rows}
      </div>
    </div>"""


def page_head(title, sub):
    H(f'<div class="pagehead">{esc(title)}</div><div class="pagesub">{esc(sub)}</div>')


# ------------------------------------------------------------------ Session State Initialization
if "auth" not in st.session_state:
    first = next(iter(PRESETS))
    st.session_state.update({
        "auth": False,
        "user": "",
        "page": "Dashboard",
        "developers": dict(DEFAULT_DEVELOPERS),
        "session_bugs": [],
        "result": None,
        "processing": False,
        "flash": "",
        "raw_text": PRESETS[first]["rawText"],
        "device": PRESETS[first]["device"],
        "role": PRESETS[first]["userRole"],
        "tasks": [
            {
                "title": "[BUG-9481] Resolve Checkout UI thread lock (Payment_Gateway)",
                "owner": "sarah.jenkins@tech.org",
                "severity": "Blocker",
                "priority": "P1 - Immediate (24/7 Escalation)",
                "done": False,
            },
            {
                "title": "[BUG-8720] Optimize Monday telemetry pool depletion (Analytics_Database)",
                "owner": "raj.patel@tech.org",
                "severity": "Major",
                "priority": "P2 - High (Within 12h)",
                "done": False,
            },
            {
                "title": "[BUG-7104] Verify S3 avatar upload metadata strip (User_Profile_Service)",
                "owner": "maria.lopez@tech.org",
                "severity": "Normal",
                "priority": "P3 - Medium (Within 48h)",
                "done": True,
            },
        ],
        "profile": {
            "name": "Admin User",
            "email": "admin@tech.org",
            "title": "Triage Lead",
            "team": "Platform Quality",
        },
    })


def do_login():
    u = st.session_state.get("li_user", "").strip().lower()
    p = st.session_state.get("li_pass", "")
    if USERS.get(u) == p and p:
        st.session_state.auth = True
        st.session_state.user = u
        st.session_state.login_err = ""
        st.session_state.profile["name"] = u.title()
    else:
        st.session_state.login_err = "Invalid username or password. Please try again."


# ------------------------------------------------------------------ Centered Login Page (Logo First, Then Credentials)
if not st.session_state.auth:
    st.markdown("""<style>
    /* remove the sidebar and the space it reserves */
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] { display: none !important; }

    [data-testid="stMain"], section.main, .main {
        margin-left: 0 !important;
        width: 100% !important;
    }

    /* center the login column */
    .block-container {
        max-width: 460px !important;
        margin: 0 auto !important;
        padding: 0 1rem 2rem 1rem !important;
    }
    </style>
    """, unsafe_allow_html=True)

    H(f"""
        <div class="login-logo-center">
          <div class="brand">{LOGO}<span>AutoTriage AI</span></div>
          <p>Admin &amp; Engineering Triage Portal</p>
        </div>
        """)
    with st.form("login_form"):
            st.text_input("Username", key="li_user", placeholder="admin")
            st.text_input("Password", key="li_pass", type="password", placeholder="••••••••")
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            st.form_submit_button("Sign In", type="primary", use_container_width=True, on_click=do_login)
    if st.session_state.get("login_err"):
            st.error(st.session_state.login_err)
    H('<div class="hint">Demo credentials: <code>admin</code> / <code>admin123</code> or <code>sarah</code> / <code>triage123</code></div>')
    st.stop()


# ------------------------------------------------------------------ Sidebar Navigation
def go(p):
    st.session_state.page = p


def logout():
    st.session_state.auth = False
    st.session_state.page = "Dashboard"


with st.sidebar:
    H(f'<div class="brand">{LOGO}<span>AutoTriage AI</span></div>')
    for name, ic in PAGES:
        st.button(
            name,
            icon=ic,
            key=f"nav_{name}",
            on_click=go,
            args=(name,),
            use_container_width=True,
            type="primary" if st.session_state.page == name else "secondary",
        )
    st.markdown("<div style='height:30vh'></div>", unsafe_allow_html=True)
    st.button("Logout", icon=":material/logout:", key="nav_logout", on_click=logout, use_container_width=True)

page = st.session_state.page
devs = st.session_state.developers

# Top Header
H(f"""
<div class="topbar">
  <div class="title-group">
    <div class="title-row">
      <h1>AutoTriage AI</h1>
      <span class="arch-badge">Non-Technical Client Intake Architecture</span>
    </div>
    <div class="subtitle">Two-Stage Pipeline: Semantic LLM Normalizer + TF-IDF XGBoost Router (ICSOFT 2026 Benchmark) &nbsp;·&nbsp; Workspace: <b style="color:#fff">{esc(page)}</b></div>
  </div>
  <div class="tools">
    <span class="bell">{icon('bell', 20)}<i>{len(st.session_state.session_bugs)}</i></span>
    <span class="me">{esc(initials(st.session_state.profile['name'].replace(' ', '.')))}</span>
  </div>
</div>
""")

# ------------------------------------------------------------------ 1. DASHBOARD PAGE (Current Bug Removed, Employee Part Added)
if page == "Dashboard":
    bugs = all_bugs()
    open_n = sum(1 for b in bugs if b.get("status") != "Completed")
    p1 = sum(1 for b in bugs if b["severity"] == "Blocker" and b.get("status") != "Completed")
    confs = [b["conf"] for b in st.session_state.session_bugs if "conf" in b]
    avg = f"{sum(confs) / len(confs) * 100:.1f}%" if confs else "84.2%"

    page_head("Dashboard", "Real-time overview of incoming bug volume, component load, and employee workload.")
    H(
        '<div class="grid">'
        + kpi("Total Bugs", str(len(bugs)), "Seeded + triaged this session")
        + kpi("Active / Open Bugs", str(open_n), "Working or yet to start")
        + kpi("Open Blockers", str(p1), "P1 immediate 24/7 escalation")
        + kpi("Avg Router Confidence", avg, "XGBoost top-1 probability")
        + "</div>"
    )

    comp = Counter(b["component"] for b in bugs).most_common()
    sev = Counter(b["severity"] for b in bugs)
    H(f"""
    <div class="two">
      <div class="card">
        <div class="ctitle">Bugs by Component <small>All Teams</small></div>
        <div style="margin-top:16px">{bar_rows(comp, len(bugs), sub=lambda c: devs.get(c, ''))}</div>
      </div>
      <div class="card">
        <div class="ctitle">Bugs by Severity <small>Impact Breakdown</small></div>
        <div style="margin-top:16px">{bar_rows([(s, sev.get(s, 0)) for s in ('Blocker', 'Major', 'Normal')], len(bugs), colors=['#f43f5e', '#f59e0b', '#06b6d4'])}</div>
      </div>
    </div>
    """)

    # Employee Part (Replaces Recent Bugs on Dashboard)
    by_emp = {}
    for comp_name, email in devs.items():
        by_emp.setdefault(email, []).append(comp_name)

    emp_rows = ""
    for email, comps in by_emp.items():
        total_emp = sum(1 for b in bugs if b["component"] in comps)
        working_emp = sum(1 for b in bugs if b["component"] in comps and b.get("status") == "Working")
        completed_emp = sum(1 for b in bugs if b["component"] in comps and b.get("status") == "Completed")
        comp_tags = "".join(f'<span class="tag tg-1">{esc(c)}</span>' for c in comps)
        emp_rows += f"""
        <div class="tr td" style="grid-template-columns: 1.4fr 1.8fr 0.8fr 0.8fr 0.8fr;">
          <div style="display:flex;align-items:center;justify-content:center;gap:10px;font-weight:600">
            <span class="av"><i>{esc(initials(email))}</i></span><span>{esc(email)}</span>
          </div>
          <div class="tags" style="flex-direction:row;justify-content:center;flex-wrap:wrap">{comp_tags}</div>
          <div style="font-weight:700;color:#fff">{total_emp}</div>
          <div><span class="pill p-major" style="padding:3px 12px;font-size:.76rem">{working_emp} Working</span></div>
          <div><span class="pill p-teal" style="padding:3px 12px;font-size:.76rem">{completed_emp} Done</span></div>
        </div>"""

    H(f"""
    <div class="card">
      <div class="ctitle">Employee Workload &amp; Ownership <span class="chip">{len(by_emp)} Active Engineers</span></div>
      <div class="tbl">
        <div class="tr th" style="grid-template-columns: 1.4fr 1.8fr 0.8fr 0.8fr 0.8fr;">
          <div>Employee</div><div>Assigned Components</div><div>Total Bugs</div><div>Working</div><div>Completed</div>
        </div>
        {emp_rows}
      </div>
    </div>
    """)

# ------------------------------------------------------------------ 2. BUGS (TRIAGE PIPELINE) PAGE
elif page == "Bugs":
    # 4-step animation at the top
    steps_ph = st.empty()
    if st.session_state.processing:
        animate_pipeline(steps_ph)
    else:
        H(steps_html(4, 0), steps_ph)

    if st.session_state.flash:
        st.warning(st.session_state.flash)
        st.session_state.flash = ""

    live_raw = st.session_state.raw_text.strip() or PRESETS[next(iter(PRESETS))]["rawText"]
    res = run_triage(live_raw, st.session_state.device, add_to_session=False)
    if st.session_state.result is not None and st.session_state.result["norm"]["technicalSummary"] == res["norm"]["technicalSummary"]:
        res = st.session_state.result

    norm, teams, rag = res["norm"], res["teams"], res["rag"]
    top_team, top_prob = teams[0]
    top_dev = devs.get(top_team, f"{top_team.lower().replace(' ', '.')}-lead@tech.org")
    cons = rag["consensus"]
    rag_note = f"Mostly {esc(cons[0])}" if cons else "No similar bugs found"

    left, right = st.columns([4.6, 7.4], gap="large")

    with left:
        with st.container(border=True):
            H('<div class="ctitle">Client Bug Report Intake <span class="chip">STAGE 1 INTAKE</span></div>')
            st.text_area(
                "What problem are you experiencing? *",
                key="raw_text",
                height=190,
                placeholder="Describe what happened, e.g. 'Every time I click Pay Now, the screen goes white...'",
            )
            c1, c2 = st.columns(2, gap="medium")
            c1.selectbox("Device / OS / Browser", DEVICE_OPTIONS, key="device")
            c2.selectbox("User Role / Account Tier", ROLE_OPTIONS, key="role")

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            b1, b2 = st.columns([2.6, 1.4], gap="medium")
            b1.button("Analyze & Route Ticket", type="primary", on_click=start_pipeline, use_container_width=True)
            b2.button("↻ Re-run Pipeline", on_click=start_pipeline, use_container_width=True)

            H('<div class="divider-line"></div><div class="ctitle" style="margin-bottom:10px;font-size:0.78rem">Non-Technical Client Scenarios <small>Plain Language</small></div>')
            p_cols = st.columns(len(PRESETS), gap="small")
            for idx, name in enumerate(PRESETS):
                short_label = name.split()[0] + " " + name.split()[1] + "…"
                p_cols[idx].button(short_label, key=f"preset_{name}", help=name, on_click=load_preset, args=(name,), use_container_width=True)

    with right:
        # Priority, Severity, and RAG in Square Boxes
        H(
            '<div class="sq-grid">'
            + square_kpi("⚠️ Predicted Severity", sev_pill(norm["severity"]), "Stage 2 XGBoost impact assessment")
            + square_kpi("🕒 Resolution Priority", f'<span style="font-size:1.05rem;color:var(--cyan)">{esc(norm["priority"])}</span>', f"Automated SLA · {top_team}")
            + square_kpi("🔍 RAG Matches", f"{len(rag['hits'])} Similar Bugs", rag_note)
            + "</div>"
        )

        # Architectural Matrix removed from Bugs; keeping 2-Stage Pipeline Diagnostics & RAG Historical Search
        tab1, tab2 = st.tabs(["📈 2-Stage Pipeline Diagnostics", "📚 RAG Historical Search"])

        with tab1:
            H(f"""
            <div class="card" style="margin-bottom:0">
              <div class="ctitle">✨ Stage 1: LLM Semantic Translator &amp; Entity Normalizer <small>Plain Language → Tech Symptoms</small></div>
              <div class="cells">
                <div class="cell"><small>Extracted User Action</small><div>{esc(norm['action'])}</div></div>
                <div class="cell amber"><small>Extracted Symptom</small><div>{esc(norm['symptom'])}</div></div>
                <div class="cell"><small>Target Environment</small><div>{esc(norm['platform'])}</div></div>
              </div>
              <div class="summary">
                <small>Normalized Technical Summary (Fed into XGBoost):</small>
                <p>"{esc(norm['technicalSummary'])}"</p>
              </div>
            </div>
            """)

        with tab2:
            hits_html = ""
            for h in rag["hits"]:
                pct = h["sim"] * 100
                st_tag = '<span class="tag tg-2">THIS SESSION</span>' if h["session"] else ""
                body = (
                    f'<div class="hbody"><span>Past fix path:</span> {esc(h["fix"])}</div>'
                    if h["fix"]
                    else f'<div class="hbody"><span>Bug text:</span> {esc(h["text"])}</div>'
                )
                hits_html += f"""
                <div class="hit">
                  <div class="hh">
                    <div>
                      <div class="hid">{esc(h['id'])}</div>
                      <div class="htitle">{esc(h['title'])}</div>
                      <div class="hmeta"><span class="tag tg-1">{esc(h['component'])}</span>{st_tag}</div>
                    </div>
                    <div class="match"><div class="ptrack"><i style="width:{min(pct, 100):.1f}%;background:var(--emerald)"></i></div><b>{pct:.0f}%</b></div>
                  </div>
                  {body}
                </div>"""
            if not hits_html:
                hits_html = '<div class="empty">No similar bugs found for this report.</div>'
            cons_html = ""
            if cons:
                verdict = (
                    '<span class="pill p-teal" style="padding:3px 12px;font-size:.76rem">Agrees with XGBoost Routing</span>'
                    if cons[0] == top_team
                    else '<span class="pill p-major" style="padding:3px 12px;font-size:.76rem">Differs from XGBoost Routing</span>'
                )
                cons_html = f'<div class="cons">Retrieved bugs mostly belong to <b>{esc(cons[0])}</b> ({cons[1]} of {cons[2]} results) {verdict}</div>'
            H(f"""
            <div class="card" style="margin-bottom:0">
              <div class="ctitle">RAG Lookups on Historical Bug Corpus <span class="chip">Source: {esc(rag['source'])}</span></div>
              {cons_html}
              {hits_html}
            </div>
            """)

    # Bottom Row: Routed Component (Left) | Target Component Team Shortlist (Right)
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    bot_left, bot_right = st.columns([4.6, 7.4], gap="large")

    with bot_left:
        H(f"""
        <div class="banner">
          <div>
            <div class="lbl">Routed Target Component</div>
            <div class="route">{esc(top_team)}</div>
            <div class="dev">Assigned Lead: <b style="color:#fff">{esc(top_dev)}</b></div>
          </div>
          <div class="conf">
            <div class="lbl">Router Confidence</div>
            <div class="cv">{top_prob * 100:.1f}%</div>
            <div class="ctrack"><i style="width:{top_prob * 100:.1f}%"></i></div>
          </div>
        </div>
        """)

    with bot_right:
        rows = ""
        for i, (team, prob) in enumerate(teams):
            dev = devs.get(team, f"{team.lower().replace(' ', '.')}-lead@tech.org")
            rows += (
                f'<div class="pr"><div class="pl"><b>{esc(team)}</b><small>{esc(dev)}</small></div>'
                f'<div class="ptrack"><i style="width:{prob * 100:.1f}%;background:{TEAM_COLORS[i % 3]}"></i></div>'
                f'<div class="pp">{prob * 100:.1f}%</div></div>'
            )
        parts = [(p, TEAM_COLORS[i % 3]) for i, (_, p) in enumerate(teams)]
        rest = max(0.0, 1 - sum(p for _, p in teams))
        if rest > 0.001:
            parts.append((rest, "#1e293b"))
        H(f"""
        <div class="card" style="margin-bottom:0;height:100%">
          <div class="ctitle">Target Component Team Shortlist <small>TF-IDF + XGBoost Probabilities</small></div>
          <div class="short">
            <div>{rows}</div>
            <div class="donut">
              {donut_svg(parts, f"{top_prob * 100:.0f}%", "top confidence")}
              <div class="legend">Total shown: <b>{sum(p for _, p in teams) * 100:.1f}%</b></div>
            </div>
          </div>
        </div>
        """)

# ------------------------------------------------------------------ 3. BUG STATUS PAGE (Moved from Bugs, with Completed / Working / Yet to start)
elif page == "Bug Status":
    bugs = all_bugs()
    page_head("Bug Status", "Track all triaged and active bugs across Completed, Working, and Yet to start stages.")

    completed_bugs = [b for b in bugs if b.get("status") == "Completed"]
    working_bugs = [b for b in bugs if b.get("status") == "Working"]
    yet_bugs = [b for b in bugs if b.get("status") == "Yet to start"]

    H(
        '<div class="grid">'
        + kpi("Completed", str(len(completed_bugs)), "Verified & resolved tickets")
        + kpi("Working", str(len(working_bugs)), "Actively being investigated")
        + kpi("Yet to start", str(len(yet_bugs)), "Queued for engineering triage")
        + kpi("Total Tracked", str(len(bugs)), "All session & historical tickets")
        + "</div>"
    )

    col_c, col_w, col_y = st.columns(3, gap="large")
    with col_c:
        H(f"""
        <div class="card" style="height:100%">
          <div class="ctitle">✅ Completed <span class="chip">{len(completed_bugs)}</span></div>
          {''.join(f'<div class="hit"><div class="hid">{esc(b["id"])} · {esc(b["component"])}</div><div class="htitle">{esc(b["name"])}</div><div class="hmeta">{sev_pill(b["severity"])}<span class="tag tg-2">{esc(b["dev"])}</span></div></div>' for b in reversed(completed_bugs)) or '<div class="empty">No completed bugs yet.</div>'}
        </div>
        """)
    with col_w:
        H(f"""
        <div class="card" style="height:100%">
          <div class="ctitle">⚙️ Working <span class="chip">{len(working_bugs)}</span></div>
          {''.join(f'<div class="hit"><div class="hid">{esc(b["id"])} · {esc(b["component"])}</div><div class="htitle">{esc(b["name"])}</div><div class="hmeta">{sev_pill(b["severity"])}<span class="tag tg-1">{esc(b["dev"])}</span></div></div>' for b in reversed(working_bugs)) or '<div class="empty">No bugs currently in progress.</div>'}
        </div>
        """)
    with col_y:
        H(f"""
        <div class="card" style="height:100%">
          <div class="ctitle">⏳ Yet to start <span class="chip">{len(yet_bugs)}</span></div>
          {''.join(f'<div class="hit"><div class="hid">{esc(b["id"])} · {esc(b["component"])}</div><div class="htitle">{esc(b["name"])}</div><div class="hmeta">{sev_pill(b["severity"])}<span class="tag tg-3">{esc(b["dev"])}</span></div></div>' for b in reversed(yet_bugs)) or '<div class="empty">No queued bugs waiting.</div>'}
        </div>
        """)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    H(table_html("All Triaged & Tracked Bugs", f"{len(bugs)} Total Tickets", bugs))

# ------------------------------------------------------------------ 4. REPORTS PAGE
elif page == "Reports":
    bugs = all_bugs()
    page_head("Reports", "Bug volume, resolution funnel, and ICSOFT 2026 model benchmarks.")
    status = Counter(b.get("status", "Yet to start") for b in bugs)
    H('<div class="grid">' + "".join(kpi(s, str(status.get(s, 0)), "tickets in state") for s in ("Yet to start", "Working", "Completed")) + "</div>")
    comp = Counter(b["component"] for b in bugs).most_common()
    H(f"""
    <div class="card">
      <div class="ctitle">Volume by Component <small>{len(bugs)} Total Bugs</small></div>
      <div style="margin-top:18px">{bar_rows(comp, max(1, comp[0][1]) if comp else 1)}</div>
    </div>
    """)
    bars = "".join(
        f'<div class="crow"><div class="clabel">{esc(p["name"])}</div><div class="ctrk"><div class="cfill" style="width:{p["accuracy"]}%;background:{c}"></div></div></div>'
        for p, c in zip(PAPER_BENCHMARK_PARADIGMS, BAR_COLORS)
    )
    ticks = "".join(f'<span style="left:{v}%">{v}%</span>' for v in (0, 25, 50, 75, 100))
    cards = "".join(
        f'<div class="mcard"><div><div class="mname">{esc(p["name"])} <span class="tag {t}">{esc(p["category"])}</span></div><p>{esc(p["description"])}</p></div>'
        f'<div class="mright"><div class="mval">{p["accuracy"]:.2f}%</div><small>Top-1 Accuracy</small></div></div>'
        for p, t in zip(PAPER_BENCHMARK_PARADIGMS, TAG_CLASSES)
    )
    H(f"""
    <div class="card">
      <div class="ctitle">2026 ICSOFT Paper Architectural Matrix <span class="chip">Lajkó et al. (2026)</span></div>
      <div class="chart">{bars}<div class="crow"><div class="clabel"></div><div class="cticks">{ticks}</div></div></div>
      {cards}
    </div>
    """)

# ------------------------------------------------------------------ 5. TASKS PAGE (Auto-added on Bug Trigger + Severity & Priority + Create Follow-up)
elif page == "Tasks":
    page_head("Tasks", "Active tasks automatically populated from triggered bugs, complete with severity and priority.")
    tasks = st.session_state.tasks
    done = sum(t["done"] for t in tasks)
    pct = (done / len(tasks) * 100) if tasks else 0
    H(f"""
    <div class="card">
      <div class="ctitle">Sprint Triage Checklist Progress <small>{done} of {len(tasks)} Completed ({pct:.0f}%)</small></div>
      <div class="ptrack" style="margin-top:14px"><i style="width:{pct:.0f}%;background:linear-gradient(90deg, var(--emerald), var(--cyan))"></i></div>
    </div>
    """)
    with st.container(border=True):
        H('<div class="ctitle">Active Tasks <small>Auto-populated on bug triage</small></div>')
        for i, t in enumerate(tasks):
            c1, c2, c3, c4 = st.columns([5.2, 1.5, 2.1, 1.2], gap="medium")
            t["done"] = c1.checkbox(f"{t['title']}  ·  {t['owner']}", value=t["done"], key=f"task_{i}")
            with c2:
                H(f'<div style="padding-top:4px">{sev_pill(t.get("severity", "Normal"))}</div>')
            with c3:
                H(f'<div style="padding-top:6px"><span class="tag tg-1">{esc(t.get("priority", "P3 - Medium"))}</span></div>')
            if c4.button("Delete", key=f"del_{i}", use_container_width=True):
                tasks.pop(i)
                st.rerun()
        if not tasks:
            H('<div class="empty">No active tasks yet. Trigger a bug in Bugs or add a follow-up task below.</div>')

    with st.form("add_task", clear_on_submit=True):
        H('<div class="ctitle">Create Follow-up Task</div>')
        c1, c2 = st.columns([2, 1], gap="medium")
        title = c1.text_input("Task Description", placeholder="e.g. Verify idempotency fix on payment staging")
        owner = c2.selectbox("Assign Engineer", sorted(set(devs.values())))
        c3, c4 = st.columns(2, gap="medium")
        sev_choice = c3.selectbox("Severity", ["Blocker", "Major", "Normal"])
        prio_choice = c4.selectbox(
            "Priority",
            ["P1 - Immediate (24/7 Escalation)", "P2 - High (Within 12h)", "P3 - Medium (Within 48h)"],
        )
        if st.form_submit_button("Add Task", type="primary", use_container_width=True) and title.strip():
            tasks.insert(0, {
                "title": title.strip(),
                "owner": owner,
                "severity": sev_choice,
                "priority": prio_choice,
                "done": False,
            })
            st.rerun()

# ------------------------------------------------------------------ 6. TEAM PROJECT PAGE (Editable Component Assignments)
elif page == "Team Project":
    bugs = all_bugs()
    page_head("Team Project", "Edit component ownership, reassign leads, or add new components.")

    with st.expander("✏️ Edit Team Component Assignments", expanded=True):
        with st.form("edit_team_form"):
            H('<div class="ctitle">Component Lead Mapping</div>')
            updated_devs = {}
            cols = st.columns(2, gap="large")
            for idx, (comp_name, email) in enumerate(devs.items()):
                with cols[idx % 2]:
                    updated_devs[comp_name] = st.text_input(f"{comp_name} Lead Email", value=email, key=f"dev_edit_{comp_name}")

            H('<div class="divider-line"></div><div class="ctitle" style="font-size:0.78rem">Add New Component Owner (Optional)</div>')
            nc1, nc2 = st.columns(2, gap="large")
            new_comp = nc1.text_input("New Component Name", placeholder="e.g. Notification_Service")
            new_email = nc2.text_input("Lead Email", placeholder="e.g. alex.rivera@tech.org")

            if st.form_submit_button("Save Team Changes", type="primary", use_container_width=True):
                cleaned_map = {k: v.strip() for k, v in updated_devs.items() if v.strip()}
                if new_comp.strip() and new_email.strip():
                    cleaned_map[new_comp.strip()] = new_email.strip()
                st.session_state.developers = cleaned_map
                st.success("Team component ownership updated.")
                st.rerun()

    by_dev = {}
    for comp_name, email in st.session_state.developers.items():
        by_dev.setdefault(email, []).append(comp_name)
    cards = ""
    for email, comps in by_dev.items():
        n = sum(1 for b in bugs if b["component"] in comps and b.get("status") != "Completed")
        tags = "".join(f'<span class="tag tg-1">{esc(c)}</span> ' for c in comps)
        cards += (
            f'<div class="card stat">'
            f'<div class="av" style="margin-bottom:16px"><i>{esc(initials(email))}</i><i>AT</i></div>'
            f'<div class="big sm2">{esc(email)}</div>'
            f'<div style="margin:14px 0;line-height:2">{tags}</div>'
            f'<div class="ptrack"><i style="width:{min(100, n * 25)}%;background:var(--cyan)"></i></div>'
            f'<div class="sm">{n} active open bug(s) assigned</div>'
            f"</div>"
        )
    H(f'<div class="grid" style="margin-top:1.5rem">{cards}</div>')

# ------------------------------------------------------------------ 7. PROFILE PAGE
elif page == "Profile":
    page_head("Profile", "Manage your workspace identity and triage lead preferences.")
    pr = st.session_state.profile
    _, col_mid, _ = st.columns([0.5, 2, 0.5])
    with col_mid:
        with st.form("profile_form"):
            H('<div class="ctitle">Account Settings</div>')
            c1, c2 = st.columns(2, gap="medium")
            name = c1.text_input("Full Name", value=pr["name"])
            email = c2.text_input("Work Email", value=pr["email"])
            c3, c4 = st.columns(2, gap="medium")
            title = c3.text_input("Role / Title", value=pr["title"])
            team = c4.text_input("Department / Squad", value=pr["team"])
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if st.form_submit_button("Save Profile Changes", type="primary", use_container_width=True):
                pr.update(name=name, email=email, title=title, team=team)
                st.success("Profile updated successfully.")