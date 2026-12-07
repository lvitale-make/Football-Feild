"""Football Field Valuation Tool: DCF, comparable companies and precedent transactions.

Run locally:  streamlit run app.py
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import importlib

import dcf
import edgar

# The hosting server can keep an older copy of edgar.py in memory after an update; reload if so
if not hasattr(edgar, "NET_INCOME"):
    edgar = importlib.reload(edgar)

st.set_page_config(page_title="Football Field | Valuation", page_icon="📈", layout="wide")

# Keep every input alive when its method tab isn't on screen (Streamlit drops widget values it
# doesn't draw). Data editors and buttons can't be re-set this way, so they're skipped.
for _key in list(st.session_state.keys()):
    if _key.endswith("_ed") or _key.startswith(("btn_", "FormSubmitter")):
        continue
    try:
        st.session_state[_key] = st.session_state[_key]
    except Exception:
        pass

DEFAULT_RF = 0.0425       # used only if FRED and Yahoo are both unreachable
DEFAULT_TG = 0.025        # long-run nominal growth, about inflation + real GDP
DEFAULT_CONTROL = 0.30    # median US control premium (Hanouna, Sarin & Shapiro)
DATA_VERSION = 9          # bump when edgar.py output changes, so old cached data isn't reused
NAVY, BLUE, TEAL, PURPLE, GREY = "#0B3D91", "#5B8BD9", "#1F8A8A", "#5E4B9C", "#C3CCD9"
INK, MUTED, GOLD, RED = "#14213D", "#6B7A90", "#E0A100", "#B3122E"
PCTL = {"25th": 0.25, "Median": 0.50, "75th": 0.75}
MULTS = {"EV/EBITDA": "EV / EBITDA", "EV/Revenue": "EV / Revenue", "P/E": "P / E"}
METHODS = ["DCF", "Comparable Companies", "Precedent Transactions"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput, .stNumberInput, button, input {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.ff-bar { display:flex; justify-content:space-between; align-items:center;
          border-bottom:1px solid #E3E8EF; padding:0 0 .7rem 0; margin-bottom:1.2rem; }
.ff-brand { font-weight:700; font-size:1.05rem; color:#0B3D91; letter-spacing:.02em; }
.ff-brand span { color:#14213D; font-weight:500; }
.ff-tag { font-size:.78rem; color:#6B7A90; }
.ff-co { font-size:2.1rem !important; font-weight:700; color:#14213D; margin:0; line-height:1.2; }
.ff-meta { color:#6B7A90; font-size:.9rem; margin:.3rem 0 1rem 0; }
.ff-meta b { color:#14213D; }
.ff-label { text-transform:uppercase; font-size:.72rem; font-weight:600; letter-spacing:.08em;
            color:#6B7A90; margin:.55rem 0 .5rem 0; }
div[data-testid="stMetric"] { background:#F7F9FC; border:1px solid #E3E8EF; border-radius:10px;
                              padding:14px 18px; }
div[data-testid="stMetricLabel"] p { font-size:.78rem; color:#6B7A90; text-transform:uppercase;
                                     letter-spacing:.05em; font-weight:600; }
div[data-testid="stMetricValue"] { font-weight:700; color:#14213D; }
div[data-testid="stNumberInput"] input { font-weight:600; }
[data-testid="stCaptionContainer"] { color:#7A889C; margin-top:-.35rem; }
section[data-testid="stSidebar"] { background:#F7F9FC; border-right:1px solid #E3E8EF; }
button[data-baseweb="tab"] p { font-weight:600; }
div[data-testid="stAlert"] { border-radius:10px; }
.ff-build { width:100%; border-collapse:collapse; }
.ff-build td { padding:6px 10px; border-bottom:1px solid #EEF1F5; font-size:.9rem; color:#3A4A63; }
.ff-build td:last-child { text-align:right; font-weight:600; color:#14213D; }
.ff-build tr.tot td { border-top:1.5px solid #14213D; font-weight:700; color:#0B3D91; }
/* method switcher looks like page tabs */
.st-key-method { border-bottom:1px solid #E3E8EF; margin-bottom:.8rem; padding-bottom:.6rem; }
.st-key-method button { font-weight:600; padding:.45rem 1.1rem; }
</style>
""", unsafe_allow_html=True)


# ---------- data (cached) ----------
class _Incomplete(Exception):
    """Raised inside a cached function so a partial / failed lookup isn't cached."""
    def __init__(self, value):
        self.value = value


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_company(ticker, version):
    return edgar.load_company(ticker)


@st.cache_data(ttl=15 * 60, show_spinner=False)
def _get_market(ticker, version):
    out = edgar.market_data(ticker)
    if not out.get("industry_key"):
        raise _Incomplete(out)
    return out


def get_market(ticker):
    try:
        return _get_market(ticker, DATA_VERSION)
    except _Incomplete as e:
        return e.value


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_rf(version):
    return edgar.risk_free_rate()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_erp(version):
    return edgar.damodaran_erp()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_beta(ticker, version):
    return edgar.regression_beta(ticker)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _get_peers(ticker, industry_key, sector_key):
    out = edgar.find_peers(ticker, industry_key, sector_key)
    if not out:
        raise _Incomplete(out)
    return out


def get_peers(ticker, industry_key, sector_key):
    if not industry_key and not sector_key:
        return []
    try:
        return _get_peers(ticker, industry_key, sector_key)
    except _Incomplete:
        return []


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_peer_table(tickers: tuple, version):
    def one(t):
        try:
            return edgar.peer_multiple(t)
        except Exception as e:
            return {"Ticker": t, "Company": f"couldn't load ({e})"}
    with ThreadPoolExecutor(max_workers=4) as pool:  # SEC allows 10 requests/sec
        rows = list(pool.map(one, tickers))
    return pd.DataFrame(rows)


# ---------- helpers ----------
def clip(x, lo, hi, fallback):
    if x is None or not np.isfinite(x):
        return fallback
    return float(min(max(x, lo), hi))


def safe_ratio(nums, dens):
    pairs = [(n, d) for n, d in zip(nums, dens) if n is not None and d not in (None, 0)]
    return float(np.mean([n / d for n, d in pairs])) if pairs else None


def fmt_px(x):
    return "n/a" if x is None or not np.isfinite(x) else f"${x:,.2f}"


def fmt_mm(x):
    return "n/a" if x is None or not np.isfinite(x) else f"${x:,.0f}mm"


def fmt_x(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.1f}x"


def ss(key, default):
    """Value of an input drawn elsewhere on the page (from the last run), else the default."""
    v = st.session_state.get(key, default)
    return default if v is None else v


def ss_pct(key, default):
    v = st.session_state.get(key)
    return default if v is None else v / 100


def num(container, label_, default, key, **kw):
    """Number box that never passes a default once the input has a value (avoids Streamlit warnings)."""
    if key in st.session_state:
        return container.number_input(label_, key=key, **kw)
    return container.number_input(label_, value=default, key=key, **kw)


def pct_box(label_, default, key, step=0.25, help=None, container=st):
    return num(container, label_, round(default * 100, 2), key, step=step, format="%.2f", help=help) / 100


def seg(container, label_, options, default, key, **kw):
    if key in st.session_state:
        out = container.segmented_control(label_, options, key=key, **kw)
    else:
        out = container.segmented_control(label_, options, default=default, key=key, **kw)
    return out or default


def label(text, container=st):
    container.markdown(f"<div class='ff-label'>{text}</div>", unsafe_allow_html=True)


def build_table(rows, container=st):
    html = "".join(f"<tr class='{r[2] if len(r) > 2 else ''}'><td>{r[0]}</td><td>{r[1]}</td></tr>" for r in rows)
    container.markdown(f"<table class='ff-build'>{html}</table>", unsafe_allow_html=True)


def quartiles(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return {p: float(s.quantile(v)) for p, v in PCTL.items()} if len(s) >= 2 else None


def apply_editor(base: pd.DataFrame, key: str) -> pd.DataFrame:
    """Rebuild what a data editor currently shows from its saved edits (it's drawn lower down)."""
    df = base.copy().reset_index(drop=True)
    state = st.session_state.get(key) or {}
    for idx, changes in state.get("edited_rows", {}).items():
        for col, v in changes.items():
            if col in df.columns and int(idx) < len(df):
                df.loc[int(idx), col] = v
    dels = [int(i) for i in state.get("deleted_rows", []) if int(i) < len(df)]
    df = df.drop(index=dels)
    adds = [r for r in state.get("added_rows", []) if r]
    if adds:
        df = pd.concat([df, pd.DataFrame(adds)], ignore_index=True)
    return df.reset_index(drop=True)


def reset_assumptions():
    """Every assumption back to the value pulled from the data. Keeps the ticker, the open tab and
    any deals you typed in."""
    keep = ("ticker", "manual", "method")
    for key in list(st.session_state.keys()):
        if key in keep or key.startswith(("deals_", "dealver_")):
            continue
        del st.session_state[key]


def reset_button(container, tag):
    container.button("↺ Reset to defaults", on_click=reset_assumptions, width="stretch", key=f"btn_reset_{tag}",
                     help="Puts every assumption back to the value pulled from the data")


# ---------- sidebar ----------
label("Company", st.sidebar)
if "ticker" in st.session_state:
    ticker = st.sidebar.text_input("Ticker", key="ticker").upper().strip()
else:
    ticker = st.sidebar.text_input("Ticker", value="AAPL", key="ticker").upper().strip()
manual = st.sidebar.toggle("Enter company data by hand", key="manual",
                           help="For private companies, or if the SEC pull fails.")
with st.sidebar.expander("Range settings"):
    st.caption("DCF perpetuity bar: WACC ± and growth ±. Multiple-based bars: peer 25th–75th percentile.")
    wacc_w = pct_box("WACC ± (%)", 0.01, "ww", step=0.25)
    tg_w = pct_box("Perpetuity growth ± (%)", 0.005, "tgw", step=0.25)
k = ticker or "manual"

# ---------- load ----------
co, mkt, err = None, {}, None
if ticker and not manual:
    with st.spinner(f"Pulling {ticker} from SEC EDGAR..."):
        try:
            co = get_company(ticker, DATA_VERSION)
        except Exception as e:
            err = str(e)
        mkt = get_market(ticker)
if err:
    st.sidebar.error(f"Couldn't pull {ticker} from EDGAR: {err}. Turn on manual entry.")

hist = [r for r in (co["history"] if co else []) if r["revenue"]]
last = hist[-1] if hist else {}
last3 = hist[-3:]
fy = str(last.get("fiscal_year_end", ""))[:4]

# ---------- company data + DCF defaults ----------
src = {}
if mkt.get("growth_y1") is not None:
    g0_def = clip(mkt["growth_y1"], -0.3, 0.6, 0.06)
    src["g"] = "Analyst consensus, current FY"
elif len(hist) >= 2:
    n = min(3, len(hist) - 1)
    g0_def = clip((hist[-1]["revenue"] / hist[-1 - n]["revenue"]) ** (1 / n) - 1, -0.1, 0.4, 0.06)
    src["g"] = f"{n}-yr historical CAGR"
else:
    g0_def, src["g"] = 0.06, "Placeholder"
m_def = clip(last["ebit"] / last["revenue"] if last and last.get("ebit") is not None else None,
             -0.5, 0.7, 0.15)
src["m"] = f"FY{fy} actual (10-K)" if last else "Placeholder"
tax_def = clip(safe_ratio([r["tax"] for r in last3], [r["pretax"] for r in last3]), 0.0, 0.35, 0.21)
da_def = clip(safe_ratio([r["da"] for r in last3], [r["revenue"] for r in last3]), 0.0, 0.3, 0.04)
capex_def = clip(safe_ratio([r["capex"] for r in last3], [r["revenue"] for r in last3]), 0.0, 0.4, 0.05)

cash_def = (co["cash"] + co.get("investments", 0.0)) if co else 1_000.0
debt_def = co["debt"] if co else 2_000.0
shares_def = co["shares"] if co and co["shares"] else 500.0
price_def = float(mkt.get("price") or 0.0)
rev_def = last.get("revenue") or 10_000.0

cash = ss(f"cash_{k}", cash_def)
debt = ss(f"debt_{k}", debt_def)
shares = ss(f"sh_{k}", shares_def)
price = ss(f"px_{k}", price_def)
base_rev = ss(f"rev_{k}", rev_def)
tax = ss_pct(f"tax_{k}", tax_def)
net_debt = debt - cash
own_ebitda = ((last.get("ebit") or 0) + (last.get("da") or 0)) if last else 0
own_ni = last.get("net_income") if last else None
target_metric = {"EV/EBITDA": own_ebitda, "EV/Revenue": base_rev, "P/E": own_ni}

# WACC inputs and where each comes from
rf_live, rf_src, rf_date = (None, None, None) if manual else get_rf(DATA_VERSION)
erp_val, erp_date, erp_live = get_erp(DATA_VERSION)
beta_reg = {} if manual or not co else get_beta(ticker, DATA_VERSION)
if beta_reg:
    beta_def = round(beta_reg["adjusted"], 2)
    beta_src = f"5-yr monthly regression vs S&P 500, Blume-adjusted (raw {beta_reg['raw']:.2f})"
elif mkt.get("beta"):
    beta_def, beta_src = round(float(mkt["beta"]), 2), "Yahoo Finance 5-yr monthly beta"
else:
    beta_def, beta_src = 1.0, "Market beta (placeholder)"
kd_def = clip(last["interest"] / debt, 0.02, 0.12, 0.055) if last.get("interest") and debt else 0.055
mcap = price * shares if price else base_rev * 2
dw_def = debt / (debt + mcap) if debt + mcap else 0.0
rf = ss_pct(f"rf_{k}", rf_live or DEFAULT_RF)
beta = ss(f"beta_{k}", beta_def)
erp = ss_pct(f"erp_{k}", erp_val)
prem = ss_pct(f"prem_{k}", 0.0)
kd = ss_pct(f"kd_{k}", kd_def)
dw = ss_pct(f"dw_{k}", dw_def)
ke = rf + beta * erp + prem
kd_at = kd * (1 - tax)
capm_wacc = (1 - dw) * ke + dw * kd_at

# ---------- peer set (shared by comps, precedents and the DCF exit multiple) ----------
target_mcap = price * shares if price else None
pool, size_ok = [], set()
if co and not manual:
    with st.spinner("Finding comparable companies and pulling their financials from EDGAR..."):
        pool = list(get_peers(ticker, mkt.get("industry_key"), mkt.get("sector_key")))
added_text = ss(f"addpeers_{k}", "")
added = [t.strip().upper() for t in added_text.split(",") if t.strip()]
all_tickers = tuple(dict.fromkeys(pool + [t for t in added if t != ticker]))
peer_all = get_peer_table(all_tickers, DATA_VERSION) if all_tickers else pd.DataFrame(columns=["Ticker"])
if len(peer_all) and "EV / EBITDA" in peer_all:
    cand = peer_all.copy()
    cand["mult"] = pd.to_numeric(cand["EV / EBITDA"], errors="coerce")
    cand["mc"] = pd.to_numeric(cand.get("Market cap ($mm)"), errors="coerce")
    cand = cand[(cand["mult"] > 0) & (cand["mult"] < 75) & (cand["mc"] > 0)]
    if target_mcap and len(cand):
        cand["dist"] = np.abs(np.log(cand["mc"] / target_mcap))
        close = cand[cand["dist"] <= np.log(10)]  # within 10x of the target's size
        cand = close if len(close) >= 3 else cand.nsmallest(5, "dist")
    size_ok = set(cand["Ticker"])
saved_inc = st.session_state.get(f"inc_{k}")
loaded = peer_all["EV / Revenue"].notna() if "EV / Revenue" in peer_all else pd.Series(False, index=peer_all.index)
base_peers = pd.DataFrame({
    "Include": [(t in saved_inc) if saved_inc is not None else (t in size_ok or t in added)
                for t in peer_all["Ticker"]],
}).join(peer_all.reset_index(drop=True))
base_peers.loc[~loaded.values, "Include"] = False
comps_ed_key = f"comps_{k}_{abs(hash(tuple(peer_all['Ticker']))) % 10**8}_ed"  # fresh editor if rows change
peers_now = apply_editor(base_peers, comps_ed_key)
inc = peers_now[peers_now["Include"] == True]  # noqa: E712
st.session_state[f"inc_{k}"] = list(inc["Ticker"])


def clean_mult(col, cap):
    s = pd.to_numeric(inc[col], errors="coerce") if col in inc else pd.Series(dtype=float)
    return s[(s > 0) & (s < cap)]


peer_mults = {"EV/EBITDA": clean_mult("EV / EBITDA", 75), "EV/Revenue": clean_mult("EV / Revenue", 40),
              "P/E": clean_mult("P / E", 150)}
peer_q = {m: quartiles(s) for m, s in peer_mults.items()}


def implied_px(mult_name, multiple):
    metric = target_metric[mult_name]
    if not metric or metric <= 0 or not shares:
        return np.nan
    if mult_name == "P/E":
        return multiple * metric / shares
    return (multiple * metric - net_debt) / shares


# ---------- DCF settings (inputs drawn in the DCF tab) ----------
pctl = ss(f"pctl_{k}", "Median")
own_mult = ((price * shares + net_debt) / own_ebitda) if price and own_ebitda > 0 else None
q_ebitda = peer_q["EV/EBITDA"]
if q_ebitda:
    em_def = q_ebitda[pctl]
    src["em"] = f"{pctl} of {len(peer_mults['EV/EBITDA'])} comps (EDGAR)"
elif own_mult and 0 < own_mult < 75:
    em_def, src["em"] = own_mult, f"{ticker}'s own current EV/EBITDA"
else:
    em_def, src["em"] = 12.0, "Placeholder — select comps"
em_def = round(em_def, 1)
em_key = f"em_{k}_{pctl}_{em_def}"
wacc_key = f"wacc_{k}_{capm_wacc:.5f}"
g0 = ss_pct(f"g0_{k}", g0_def)
m0 = ss_pct(f"m0_{k}", m_def)
wacc = ss_pct(wacc_key, capm_wacc)
tg = ss_pct(f"tg_{k}", DEFAULT_TG)
exit_mult = ss(em_key, em_def)
years = int(ss(f"yrs_{k}", 5))
g1_key, m1_key = f"g1_{k}_{g0:.4f}_{tg:.4f}", f"m1_{k}_{m0:.4f}"
g1 = ss_pct(g1_key, (g0 + tg) / 2)
m1 = ss_pct(m1_key, m0)
da_pct = ss_pct(f"da_{k}", da_def)
capex_pct = ss_pct(f"cx_{k}", capex_def)
nwc_pct = ss_pct(f"nwc_{k}", 0.10)
mid_year = ss(f"mid_{k}", True)

# ---------- comps + precedents settings ----------
c_mult = ss(f"cmult_{k}", "EV/EBITDA")
c_stat = ss(f"cstat_{k}", "Median")
c_prem = ss_pct(f"cprem_{k}", 0.0)
p_basis = ss(f"pbasis_{k}", "Comps + control premium")
p_stat = ss(f"pstat_{k}", "Median")
p_prem = ss_pct(f"pprem_{k}", DEFAULT_CONTROL)

deal_cols = ["Include", "Target", "Acquirer", "Year", "EV ($mm)", "EBITDA ($mm)"]
deal_list = st.session_state.get(f"deals_{k}", [])
deal_ver = st.session_state.get(f"dealver_{k}", 0)
deals_ed_key = f"deals_{k}_{deal_ver}_ed"
deals_base = pd.DataFrame(deal_list, columns=deal_cols)
deals = apply_editor(deals_base, deals_ed_key)
deals["Include"] = deals["Include"].fillna(True).astype(bool)
d_ev = pd.to_numeric(deals["EV ($mm)"], errors="coerce")
d_eb = pd.to_numeric(deals["EBITDA ($mm)"], errors="coerce")
deals["EV/EBITDA"] = np.where((d_eb > 0) & d_ev.notna(), d_ev / d_eb, np.nan)
deal_q = quartiles(deals.loc[deals["Include"], "EV/EBITDA"])

# ---------- run all methods ----------
a = dcf.Assumptions(years=years, growth_start=g0, growth_end=g1, margin_start=m0, margin_end=m1,
                    tax_rate=tax, da_pct=da_pct, capex_pct=capex_pct, nwc_pct=nwc_pct, wacc=wacc,
                    terminal_growth=tg, exit_multiple=exit_mult, mid_year=mid_year)
res = dcf.valuation(base_rev, a, net_debt, shares)
pg, ex = res["perpetuity"], res["exit"]
waccs = dcf.steps(wacc, wacc_w, 0.005)
tgs = dcf.steps(tg, tg_w, 0.0025)
ems = dcf.steps(exit_mult, 2.0, 0.5)
sens_pg = dcf.sensitivity(base_rev, a, net_debt, shares, waccs, tgs, "perpetuity")
sens_em = dcf.sensitivity(base_rev, a, net_debt, shares, waccs, ems, "exit")


def exit_value_at(mult):
    return dcf.valuation(base_rev, replace(a, exit_multiple=mult), net_debt, shares)["exit"]["per_share"]


# Comps: chosen multiple's peer quartiles, adjusted by any premium / discount
cq = peer_q[c_mult]
comps_px = ({p: implied_px(c_mult, v * (1 + c_prem)) for p, v in cq.items()} if cq else None)
# Precedents: deal multiples, or peer EV/EBITDA plus a control premium
if p_basis == "My deal list" and deal_q:
    pq = deal_q
    p_note = f"{int(deals['Include'].sum())} deals · EV/EBITDA {pq['25th']:.1f}x–{pq['75th']:.1f}x"
elif q_ebitda:
    pq = {p: v * (1 + p_prem) for p, v in q_ebitda.items()}
    p_note = f"Comps EV/EBITDA + {p_prem:.0%} control premium · {pq['25th']:.1f}x–{pq['75th']:.1f}x"
else:
    pq, p_note = None, ""
prec_px = {p: implied_px("EV/EBITDA", v) for p, v in pq.items()} if pq else None

# ---------- header ----------
st.markdown("<div class='ff-bar'><div class='ff-brand'>FOOTBALL FIELD <span>Valuation</span></div>"
            "<div class='ff-tag'>DCF · Comparable Companies · Precedent Transactions</div></div>",
            unsafe_allow_html=True)
name = co["name"] if co else (ticker or "Company")
bits = []
if price:
    bits += [f"<b>{fmt_px(price)}</b>", f"Mkt cap <b>{fmt_mm(price * shares)}</b>"]
if mkt.get("industry"):
    bits.append(mkt["industry"])
if co:
    bits.append(f"Source: SEC EDGAR, balance sheet {co['balance_sheet_date']}")
bits.append("$ in millions")
st.markdown(f"<div class='ff-co'>{name} <span style='color:{MUTED};font-weight:500;font-size:1.1rem'>"
            f"{ticker if co else ''}</span></div><div class='ff-meta'>{' &nbsp;·&nbsp; '.join(bits)}</div>",
            unsafe_allow_html=True)

method = seg(st, "Method", METHODS, "DCF", "method", label_visibility="collapsed")


def stat_cards(values: dict, chosen: str, title: str):
    c1, c2, c3 = st.columns(3)
    if values:
        v = values[chosen]
        c1.metric(f"{title} — {chosen.lower()}", fmt_px(v),
                  f"{v / price - 1:+.1%} vs current" if price and np.isfinite(v) else None)
        lo_, hi_ = values["25th"], values["75th"]
        c2.metric("Range (25th–75th)", f"${lo_:,.0f} – ${hi_:,.0f}" if np.isfinite(lo_) and np.isfinite(hi_) else "n/a")
    else:
        c1.metric(title, "n/a")
        c2.metric("Range (25th–75th)", "n/a")
    c3.metric("Current price", fmt_px(price) if price else "n/a")


# ================= TOP: assumptions for the selected method =================
if method == "DCF":
    hl, hr = st.columns([5, 1], vertical_alignment="bottom")
    label("Key assumptions — discounted cash flow", hl)
    reset_button(hr, "dcf")
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)
    g0 = pct_box("Revenue growth (%)", g0_def, f"g0_{k}", step=0.5, container=c1,
                 help="Year 1 growth. It fades toward the terminal growth rate over the projection.")
    c1.caption(src["g"])
    m0 = pct_box("EBIT margin (%)", m_def, f"m0_{k}", step=0.5, container=c2)
    c2.caption(src["m"])
    wacc = pct_box("WACC (%)", capm_wacc, wacc_key, step=0.25, container=c3)
    c3.caption("Built in the WACC tab below")
    tg = pct_box("Terminal growth (%)", DEFAULT_TG, f"tg_{k}", step=0.25, container=c4)
    c4.caption("Long-run inflation + real GDP")
    exit_mult = num(c5, "Exit multiple (EV/EBITDA)", em_def, em_key, step=0.5, format="%.1f")
    c5.caption(src["em"])
    years = int(num(c6, "Projection years", 5, f"yrs_{k}", min_value=3, max_value=15, step=1))
    c6.caption("Years of projected FCF")
    if wacc <= tg:
        st.error("WACC has to be above terminal growth for the perpetuity method to work.")
    label("Implied value per share")
    h1, h2, h3 = st.columns(3)
    h1.metric("Perpetuity growth method", fmt_px(pg["per_share"]) if pg else "n/a",
              f"{pg['per_share'] / price - 1:+.1%} vs current" if pg and price else None)
    h2.metric("Exit multiple method", fmt_px(ex["per_share"]),
              f"{ex['per_share'] / price - 1:+.1%} vs current" if price else None)
    h3.metric("Current price", fmt_px(price) if price else "n/a")

elif method == "Comparable Companies":
    hl, hr = st.columns([5, 1], vertical_alignment="bottom")
    label("Key assumptions — trading comparables", hl)
    reset_button(hr, "comps")
    c1, c2, c3 = st.columns(3)
    c_mult = seg(c1, "Multiple", list(MULTS), "EV/EBITDA", f"cmult_{k}")
    metric_name = {"EV/EBITDA": "EBITDA", "EV/Revenue": "revenue", "P/E": "net income"}[c_mult]
    c1.caption(f"Applied to {ticker or 'the'} FY{fy} {metric_name}: {fmt_mm(target_metric[c_mult])}")
    c_stat = seg(c2, "Peer multiple", list(PCTL), "Median", f"cstat_{k}")
    c2.caption(f"{len(peer_mults[c_mult])} comps selected below" +
               (f" · {c_stat} {cq[c_stat]:.1f}x" if cq else ""))
    c_prem = pct_box("Premium / (discount) to peers (%)", 0.0, f"cprem_{k}", step=5.0, container=c3,
                     help="Positive if the company deserves a higher multiple than its peers")
    c3.caption("Adjusts every peer multiple")
    label("Implied value per share")
    stat_cards(comps_px, c_stat, "Comps")

else:
    hl, hr = st.columns([5, 1], vertical_alignment="bottom")
    label("Key assumptions — precedent transactions", hl)
    reset_button(hr, "prec")
    c1, c2, c3 = st.columns(3)
    p_basis = seg(c1, "Deal multiples from", ["Comps + control premium", "My deal list"],
                  "Comps + control premium", f"pbasis_{k}")
    c1.caption("Your deal list needs 2+ deals with EV and EBITDA" if p_basis == "My deal list" and not deal_q
               else ("Typed-in deals below" if p_basis == "My deal list" else "Peer EV/EBITDA × (1 + premium)"))
    p_stat = seg(c2, "Deal multiple", list(PCTL), "Median", f"pstat_{k}")
    c2.caption(f"{p_stat} {pq[p_stat]:.1f}x EV/EBITDA" if pq else "")
    if p_basis == "Comps + control premium":
        p_prem = pct_box("Control premium (%)", DEFAULT_CONTROL, f"pprem_{k}", step=5.0, container=c3,
                         help="What acquirers typically pay above the trading price")
        c3.caption("Default 30%: median US control premium")
    else:
        c3.caption(f"Applied to {ticker or 'the'} FY{fy} EBITDA: {fmt_mm(own_ebitda)}")
    label("Implied value per share")
    stat_cards(prec_px, p_stat, "Precedents")

# Widgets above may have changed values this run; recompute so the chart matches what's on screen
if method == "DCF":
    a = replace(a, years=years, growth_start=g0, margin_start=m0, wacc=wacc, terminal_growth=tg,
                exit_multiple=exit_mult)
cq = peer_q[c_mult]
comps_px = ({p: implied_px(c_mult, v * (1 + c_prem)) for p, v in cq.items()} if cq else None)
if p_basis == "My deal list" and deal_q:
    pq = deal_q
    p_note = f"{int(deals['Include'].sum())} deals · EV/EBITDA {pq['25th']:.1f}x–{pq['75th']:.1f}x"
elif q_ebitda:
    pq = {p: v * (1 + p_prem) for p, v in q_ebitda.items()}
    p_note = f"Comps EV/EBITDA + {p_prem:.0%} control premium · {pq['25th']:.1f}x–{pq['75th']:.1f}x"
prec_px = {p: implied_px("EV/EBITDA", v) for p, v in pq.items()} if pq else None

# ================= MIDDLE: valuation summary (all methods) =================
# rows top to bottom: (label, sublabel, low, high, marker, marker label, color)
rows = []
if comps_px and np.isfinite(comps_px["25th"]):
    rows.append(("Comparable Companies",
                 f"{c_mult} 25th–75th: {cq['25th'] * (1 + c_prem):.1f}x–{cq['75th'] * (1 + c_prem):.1f}x"
                 + (f" ({c_prem:+.0%} adj.)" if c_prem else ""),
                 comps_px["25th"], comps_px["75th"], comps_px[c_stat], c_stat, TEAL))
if prec_px and np.isfinite(prec_px["25th"]):
    rows.append(("Precedent Transactions", p_note, prec_px["25th"], prec_px["75th"], prec_px[p_stat], p_stat, PURPLE))
if q_ebitda:
    rows.append(("DCF — Exit Multiple", f"Comps EV/EBITDA 25th–75th: {q_ebitda['25th']:.1f}x–{q_ebitda['75th']:.1f}x",
                 exit_value_at(q_ebitda["25th"]), exit_value_at(q_ebitda["75th"]), exit_value_at(exit_mult),
                 f"{exit_mult:.1f}x", NAVY))
else:
    v = sens_em.values[np.isfinite(sens_em.values)]
    if v.size:
        rows.append(("DCF — Exit Multiple", f"{ems[0]:.1f}x–{ems[-1]:.1f}x · WACC {waccs[0]:.1%}–{waccs[-1]:.1%}",
                     v.min(), v.max(), ex["per_share"], "Base", NAVY))
res = dcf.valuation(base_rev, a, net_debt, shares)
pg, ex = res["perpetuity"], res["exit"]
sens_pg = dcf.sensitivity(base_rev, a, net_debt, shares, dcf.steps(a.wacc, wacc_w, 0.005),
                          dcf.steps(a.terminal_growth, tg_w, 0.0025), "perpetuity")
v = sens_pg.values[np.isfinite(sens_pg.values)]
if v.size:
    rows.append(("DCF — Perpetuity Growth",
                 f"g {a.terminal_growth - tg_w:.2%}–{a.terminal_growth + tg_w:.2%} · "
                 f"WACC {a.wacc - wacc_w:.1%}–{a.wacc + wacc_w:.1%}",
                 v.min(), v.max(), pg["per_share"] if pg else None, "Base case", BLUE))
if mkt.get("low_52w") and mkt.get("high_52w"):
    rows.append(("52-Week Trading Range", "Low – high", mkt["low_52w"], mkt["high_52w"], None, None, GREY))
bars = list(reversed(rows))  # plotly draws index 0 at the bottom
active = {"DCF": "DCF", "Comparable Companies": "Comparable", "Precedent Transactions": "Precedent"}[method]

fig = go.Figure()
n_rows, H = len(bars), 0.30
for i, (name_, sub, lo, hi, mark, mark_name, color) in enumerate(bars):
    if name_.startswith(active):
        fig.add_shape(type="rect", xref="paper", x0=0, x1=1, y0=i - 0.5, y1=i + 0.5,
                      fillcolor="#EAF0FA", line_width=0, layer="below")
    elif i % 2 == 0:
        fig.add_shape(type="rect", xref="paper", x0=0, x1=1, y0=i - 0.5, y1=i + 0.5,
                      fillcolor="#F6F8FB", line_width=0, layer="below")
    fig.add_trace(go.Bar(y=[i], x=[hi - lo], base=[lo], orientation="h", width=2 * H,
                         marker=dict(color=color, line=dict(color="rgba(20,33,61,0.35)", width=1)),
                         showlegend=False,
                         hovertemplate=f"{name_}<br>Low {fmt_px(lo)} · High {fmt_px(hi)}<extra></extra>"))
    fig.add_annotation(x=lo, y=i, text=fmt_px(lo), xanchor="right", showarrow=False, xshift=-10,
                       font=dict(size=12, color=INK))
    fig.add_annotation(x=hi, y=i, text=fmt_px(hi), xanchor="left", showarrow=False, xshift=10,
                       font=dict(size=12, color=INK))
    if mark is not None and np.isfinite(mark):
        fig.add_shape(type="line", x0=mark, x1=mark, y0=i - H - 0.06, y1=i + H + 0.06,
                      line=dict(color=GOLD, width=5), layer="above")
        fig.add_annotation(x=mark, y=i + H + 0.06, yanchor="bottom", showarrow=False,
                           text=f"{mark_name}: <b>{fmt_px(mark)}</b>", font=dict(size=11, color=INK))
if price:
    fig.add_shape(type="line", x0=price, x1=price, y0=-0.5, y1=n_rows - 0.5,
                  line=dict(color=RED, width=1.5, dash="dash"), layer="above")
    fig.add_annotation(x=price, y=n_rows - 0.5, yanchor="bottom", showarrow=False,
                       text=f"<b>Current: {fmt_px(price)}</b>", font=dict(size=11, color=RED))
xs = [x for b in bars for x in b[2:4] if np.isfinite(x)] + ([price] if price else [])
if xs:
    span = (max(xs) - min(xs)) or max(xs) * 0.2
    fig.update_xaxes(range=[max(0, min(xs) - span * 0.22), max(xs) + span * 0.22])
fig.update_yaxes(tickmode="array", tickvals=list(range(n_rows)),
                 ticktext=[f"<b>{b[0]}</b><br><span style='font-size:10.5px;color:{MUTED}'>{b[1]}</span>"
                           for b in bars],
                 range=[-0.5, n_rows - 0.5 + 0.45], showgrid=False, zeroline=False, ticks="",
                 automargin=True, fixedrange=True)
fig.update_xaxes(showgrid=True, gridcolor="#E6EAF0", griddash="dot", tickprefix="$", zeroline=False,
                 showline=True, linecolor=INK, linewidth=1, ticks="outside", tickcolor=INK,
                 tickfont=dict(size=11), fixedrange=True)
fig.update_layout(height=130 + 100 * n_rows, margin=dict(l=10, r=50, t=20, b=40), bargap=0,
                  plot_bgcolor="white", paper_bgcolor="white",
                  font=dict(family="Inter, sans-serif", color=INK, size=12))
st.markdown(
    f"<div style='display:flex;justify-content:space-between;align-items:baseline;"
    f"border-bottom:2px solid {NAVY};padding-bottom:6px;margin-top:1.2rem'>"
    f"<span style='font-weight:700;font-size:1.05rem;color:{INK}'>Valuation Summary</span>"
    f"<span style='font-size:.8rem;color:{MUTED}'>Implied value per share ($)</span></div>",
    unsafe_allow_html=True)
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
src_bits = ["Company financials: SEC EDGAR", "Market data: Yahoo Finance"]
if rf_live:
    src_bits.append("Risk-free rate: FRED")
src_bits.append("ERP: Damodaran (NYU Stern)")
st.markdown(f"<div style='font-size:.75rem;color:{MUTED};border-top:1px solid #E3E8EF;padding-top:6px;"
            f"margin-top:-8px'>Source: {'; '.join(src_bits)}. Multiple-based bars span the 25th–75th "
            f"percentile; gold line marks the selected statistic. Highlighted row = method shown above.</div>",
            unsafe_allow_html=True)

# ================= BOTTOM: detail for the selected method =================
st.divider()

if method == "DCF":
    if price:
        iw = dcf.implied_wacc(base_rev, a, net_debt, shares, price)
        ig = dcf.implied_terminal_growth(base_rev, a, net_debt, shares, price)
        im = dcf.implied_exit_multiple(base_rev, a, net_debt, shares, price)
        lines = []
        if iw is not None:
            lines.append(f"a **{iw:.2%} WACC** at your {a.terminal_growth:.1%} terminal growth")
        if ig is not None:
            lines.append(f"**{ig:.2%} growth forever** at your {a.wacc:.2%} WACC")
        if im is not None and im > 0:
            lines.append(f"a **{im:.1f}x** exit EV/EBITDA")
        if lines:
            st.info(f"**Reality check:** to justify today's {fmt_px(price)}, the market needs "
                    + "; or ".join(lines) + ".")
    tab_model, tab_sens, tab_ops, tab_hist = st.tabs(
        ["📊 DCF model", "🔢 Sensitivity", "⚙️ Operating & company data", "📁 Historicals"])
    with tab_model:
        sub_model, sub_wacc, sub_tv = st.tabs(["Projection", "WACC", "Terminal value"])
        with sub_model:
            proj = res["projection"]
            shown = proj.copy().astype(object)
            for r in proj.index:
                fmt = {"Revenue growth": "{:.1%}", "EBIT margin": "{:.1%}", "Discount period": "{:.1f}",
                       "Discount factor": "{:.3f}"}.get(r, "{:,.0f}")
                shown.loc[r] = [fmt.format(x) for x in proj.loc[r]]
            st.dataframe(shown, width="stretch", height=36 * (len(shown) + 1) + 4)
            b1, b2 = st.columns(2)
            for col, nm, r, lbl, val in [
                (b1, "Perpetuity growth method", pg, "Implied EV/EBITDA",
                 lambda r: f"{r['implied_exit_multiple']:.1f}x"),
                (b2, "Exit multiple method", ex, "Implied perpetuity growth",
                 lambda r: f"{r['implied_perpetuity_growth']:.2%}"),
            ]:
                with col:
                    st.markdown(f"**{nm}**")
                    if r is None:
                        st.warning("Not defined (WACC ≤ growth).")
                        continue
                    st.table(pd.DataFrame({"": [
                        fmt_mm(res["sum_pv_fcf"]), fmt_mm(r["pv_terminal_value"]), fmt_mm(r["enterprise_value"]),
                        f"{r['tv_pct_of_ev']:.0%}", fmt_mm(-net_debt), fmt_mm(r["equity_value"]),
                        fmt_px(r["per_share"]), val(r)]},
                        index=["PV of FCF", "PV of terminal value", "Enterprise value", "TV % of EV",
                               "(+) Net cash / (−) net debt", "Equity value", "Implied share price", lbl]))
        with sub_wacc:
            left, right = st.columns([3, 2], gap="large")
            with left:
                label("Cost of equity")
                e1, e2 = st.columns(2)
                pct_box("Risk-free rate (%)", rf_live or DEFAULT_RF, f"rf_{k}", container=e1)
                e1.caption(f"{rf_src}, {rf_date}" if rf_live else "Live yield unavailable; default used")
                num(e2, "Beta", beta_def, f"beta_{k}", step=0.05, format="%.2f")
                e2.caption(beta_src)
                e3, e4 = st.columns(2)
                pct_box("Equity risk premium (%)", erp_val, f"erp_{k}", container=e3)
                e3.caption(f"Damodaran (NYU Stern) implied ERP, {erp_date}" + ("" if erp_live else " (last known)"))
                pct_box("Size / company premium (%)", 0.0, f"prem_{k}", container=e4)
                e4.caption("Optional add-on for small or riskier companies")
                label("Cost of debt & weights")
                d1, d2 = st.columns(2)
                pct_box("Pre-tax cost of debt (%)", kd_def, f"kd_{k}", container=d1)
                d1.caption("Interest expense ÷ total debt (EDGAR)")
                pct_box("Debt / total capital (%)", dw_def, f"dw_{k}", container=d2)
                d2.caption("Debt (EDGAR) ÷ (debt + market cap)")
            with right:
                label("WACC build")
                build_table([
                    ("Risk-free rate", f"{rf:.2%}"), ("× Beta", f"{beta:.2f}"),
                    ("× Equity risk premium", f"{erp:.2%}"), ("+ Size / company premium", f"{prem:.2%}"),
                    ("Cost of equity", f"{ke:.2%}", "tot"),
                    ("Pre-tax cost of debt", f"{kd:.2%}"), ("× (1 − tax rate)", f"{1 - tax:.1%}"),
                    ("After-tax cost of debt", f"{kd_at:.2%}", "tot"),
                    ("Equity weight", f"{1 - dw:.1%}"), ("Debt weight", f"{dw:.1%}"),
                    ("WACC", f"{capm_wacc:.2%}", "tot"),
                ])
                st.caption("Tax rate is set in the Operating tab."
                           + ("" if abs(capm_wacc - a.wacc) < 5e-5 else
                              f" You've overridden WACC to {a.wacc:.2%} above."))
        with sub_tv:
            t1, t2 = st.columns(2, gap="large")
            with t1, st.container(border=True):
                st.markdown("**Perpetuity growth (Gordon)**")
                if pg:
                    build_table([
                        ("Final-year FCF", fmt_mm(res["projection"].loc["Unlevered FCF"].iloc[-1])),
                        ("× (1 + terminal growth)", f"{1 + a.terminal_growth:.4f}"),
                        ("FCF in year N+1", fmt_mm(pg["terminal_fcf"])),
                        ("÷ (WACC − g)", f"{a.wacc - a.terminal_growth:.2%}"),
                        ("Terminal value", fmt_mm(pg["terminal_value"]), "tot"),
                        ("PV of terminal value", fmt_mm(pg["pv_terminal_value"])),
                        ("Implied EV/EBITDA", f"{pg['implied_exit_multiple']:.1f}x"),
                    ])
                st.caption("Terminal growth is set at the top.")
            with t2, st.container(border=True):
                st.markdown("**Exit multiple (EV/EBITDA)**")
                seg(st, "Comps multiple", list(PCTL), "Median", f"pctl_{k}")
                if q_ebitda:
                    st.caption(f"Comps: 25th {q_ebitda['25th']:.1f}x · median {q_ebitda['Median']:.1f}x · "
                               f"75th {q_ebitda['75th']:.1f}x")
                build_table([
                    ("Final-year EBITDA", fmt_mm(res["projection"].loc["EBITDA"].iloc[-1])),
                    ("× Exit multiple", f"{a.exit_multiple:.1f}x"),
                    ("Terminal value", fmt_mm(ex["terminal_value"]), "tot"),
                    ("PV of terminal value", fmt_mm(ex["pv_terminal_value"])),
                    ("Implied perpetuity growth", f"{ex['implied_perpetuity_growth']:.2%}"),
                ])

    def sens_table(df, col_fmt):
        out = df.copy()
        out.index = [f"{w:.2%}" for w in df.index]
        out.columns = [col_fmt(c) for c in df.columns]
        return out.style.format(fmt_px).background_gradient(cmap="RdYlGn", axis=None)

    with tab_sens:
        sens_em = dcf.sensitivity(base_rev, a, net_debt, shares, dcf.steps(a.wacc, wacc_w, 0.005),
                                  dcf.steps(a.exit_multiple, 2.0, 0.5), "exit")
        s1, s2 = st.columns(2)
        s1.markdown("**Perpetuity growth** — rows WACC, columns terminal growth")
        s1.dataframe(sens_table(sens_pg, lambda c: f"{c:.2%}"), width="stretch")
        s2.markdown("**Exit multiple** — rows WACC, columns EV/EBITDA")
        s2.dataframe(sens_table(sens_em, lambda c: f"{c:.1f}x"), width="stretch")
    with tab_ops:
        label("Operating assumptions — pre-filled from filings")
        a1, a2, a3, a4 = st.columns(4)
        pct_box("Final-year revenue growth (%)", (g0 + tg) / 2, g1_key, container=a1,
                help="Growth fades in a straight line from Year 1 to this.")
        pct_box("Final-year EBIT margin (%)", m0, m1_key, container=a1)
        pct_box("Tax rate (%)", tax_def, f"tax_{k}", container=a2, help="3-yr effective tax rate")
        pct_box("D&A (% of revenue)", da_def, f"da_{k}", container=a2, help="3-yr average")
        pct_box("CapEx (% of revenue)", capex_def, f"cx_{k}", container=a3, help="3-yr average")
        pct_box("Change in NWC (% of Δ revenue)", 0.10, f"nwc_{k}", container=a3)
        if f"mid_{k}" in st.session_state:
            a4.checkbox("Mid-year convention", key=f"mid_{k}")
        else:
            a4.checkbox("Mid-year convention", value=True, key=f"mid_{k}")
        label("Company data — SEC filings ($mm)")
        b1, b2, b3, b4, b5 = st.columns(5)
        num(b1, "Base-year revenue", float(rev_def), f"rev_{k}", step=100.0, format="%.0f")
        num(b2, "Cash & investments", float(cash_def), f"cash_{k}", step=100.0, format="%.0f",
            help="Cash + marketable securities (current and long-term)")
        num(b3, "Total debt", float(debt_def), f"debt_{k}", step=100.0, format="%.0f")
        num(b4, "Shares outstanding (mm)", float(shares_def), f"sh_{k}", step=1.0, format="%.1f")
        num(b5, "Share price", price_def, f"px_{k}", step=1.0, format="%.2f")
    with tab_hist:
        if hist:
            hdf = pd.DataFrame(co["history"]).set_index("fiscal_year_end").T
            names = {"revenue": "Revenue", "ebit": "EBIT", "da": "D&A", "capex": "CapEx", "tax": "Income tax",
                     "pretax": "Pre-tax income", "interest": "Interest expense", "net_income": "Net income"}
            hdf.index = [names.get(i, i) for i in hdf.index]
            st.caption("From 10-K filings ($mm). Blank = the company didn't report that line.")
            st.dataframe(hdf.map(lambda x: "" if x is None or pd.isna(x) else f"{x:,.0f}"), width="stretch")
        else:
            st.info("No SEC history loaded.")

elif method == "Comparable Companies":
    label("Comparable companies")
    t1, t2 = st.columns([3, 2], vertical_alignment="bottom")
    if f"addpeers_{k}" in st.session_state:
        t1.text_input("Add companies (tickers, comma-separated)", key=f"addpeers_{k}")
    else:
        t1.text_input("Add companies (tickers, comma-separated)", value="", key=f"addpeers_{k}")
    t2.caption("Pre-selected: largest companies in the same industry and sector, within 10x of this company's "
               "size. Tick or untick to change the set.")
    show = base_peers.copy()
    cols = ["Include", "Ticker", "Company", "Market cap ($mm)", "EV ($mm)", "Revenue ($mm)", "EBITDA ($mm)",
            "Net income ($mm)", "EV / Revenue", "EV / EBITDA", "P / E"]
    for c in cols:
        if c not in show:
            show[c] = np.nan
    for c in cols[3:]:
        show[c] = pd.to_numeric(show[c], errors="coerce")
    for c in cols[3:8]:
        show[c] = show[c].round(0)
    st.data_editor(
        show[cols], key=comps_ed_key, hide_index=True, width="stretch", disabled=cols[1:],
        column_config={
            "Include": st.column_config.CheckboxColumn("✓", width="small"),
            **{c: st.column_config.NumberColumn(c, format="localized") for c in cols[3:8]},
            **{c: st.column_config.NumberColumn(c, format="%.1fx") for c in cols[8:]},
        })
    label("Summary — selected companies")
    stats = []
    for nm, s in peer_mults.items():
        q_ = peer_q[nm]
        stats.append({"Multiple": nm, "Count": len(s),
                      "25th": fmt_x(q_["25th"]) if q_ else "n/a", "Median": fmt_x(q_["Median"]) if q_ else "n/a",
                      "Mean": fmt_x(float(s.mean())) if len(s) else "n/a",
                      "75th": fmt_x(q_["75th"]) if q_ else "n/a",
                      f"{ticker} today": fmt_x((price * shares + net_debt) / target_metric[nm]) if nm != "P/E"
                      and price and target_metric[nm] and target_metric[nm] > 0
                      else (fmt_x(price * shares / own_ni) if nm == "P/E" and price and own_ni and own_ni > 0 else "n/a")})
    st.dataframe(pd.DataFrame(stats), hide_index=True, width="stretch")
    if comps_px:
        mv = cq[c_stat] * (1 + c_prem)
        metric = target_metric[c_mult]
        rows_b = [(f"{c_stat} {c_mult}" + (f" ({c_prem:+.0%} adj.)" if c_prem else ""), fmt_x(mv)),
                  (f"× {ticker} FY{fy} {'net income' if c_mult == 'P/E' else c_mult.split('/')[1]}", fmt_mm(metric))]
        if c_mult == "P/E":
            rows_b += [("Equity value", fmt_mm(mv * metric), "tot")]
        else:
            rows_b += [("Enterprise value", fmt_mm(mv * metric), "tot"), ("(−) Net debt", fmt_mm(net_debt)),
                       ("Equity value", fmt_mm(mv * metric - net_debt))]
        rows_b += [("÷ Shares outstanding", f"{shares:,.1f}mm"), ("Implied share price", fmt_px(comps_px[c_stat]), "tot")]
        c_l, _ = st.columns([2, 3])
        with c_l:
            label("Implied value build")
            build_table(rows_b)
    st.caption("Multiples use each company's latest fiscal-year financials from its 10-K and today's share price. "
               "EV = market cap + debt − cash & investments. Negative or extreme multiples are left out of the stats.")

else:
    label("Precedent transactions")
    if p_basis == "Comps + control premium":
        st.caption("No free source publishes M&A deal multiples in a form this tool can read, so by default "
                   "precedents are estimated as what acquirers would pay for the selected comps: their EV/EBITDA "
                   "plus a control premium. Switch to “My deal list” at the top to use real deals you enter below.")
        if q_ebitda:
            c_l, _ = st.columns([2, 3])
            with c_l:
                build_table([
                    ("Comps EV/EBITDA — 25th", fmt_x(q_ebitda["25th"])),
                    ("Comps EV/EBITDA — median", fmt_x(q_ebitda["Median"])),
                    ("Comps EV/EBITDA — 75th", fmt_x(q_ebitda["75th"])),
                    ("× (1 + control premium)", f"{1 + p_prem:.2f}"),
                    (f"{p_stat} deal multiple", fmt_x(pq[p_stat]) if pq else "n/a", "tot"),
                    (f"× {ticker} FY{fy} EBITDA", fmt_mm(own_ebitda)),
                    ("(−) Net debt", fmt_mm(net_debt)),
                    ("Implied share price", fmt_px(prec_px[p_stat]) if prec_px else "n/a", "tot"),
                ])
    else:
        st.caption("Enter deals from merger announcements or proxy filings (EDGAR forms DEFM14A, S-4, 8-K). "
                   "EV/EBITDA is calculated for you.")
    label("My deal list")
    with st.form(f"add_deal_{k}", clear_on_submit=True, border=True):
        f1, f2, f3, f4, f5, f6 = st.columns([3, 3, 1.3, 2, 2, 1.6], vertical_alignment="bottom")
        nt = f1.text_input("Target")
        na = f2.text_input("Acquirer")
        ny = f3.text_input("Year")
        nev = f4.number_input("EV ($mm)", min_value=0.0, step=100.0, format="%.0f")
        neb = f5.number_input("EBITDA ($mm)", step=10.0, format="%.0f")
        if f6.form_submit_button("+ Add deal", width="stretch"):
            if nt and nev > 0 and neb > 0:
                st.session_state[f"deals_{k}"] = deal_list + [
                    {"Include": True, "Target": nt, "Acquirer": na, "Year": ny, "EV ($mm)": nev, "EBITDA ($mm)": neb}]
                st.session_state[f"dealver_{k}"] = deal_ver + 1
                st.rerun()
            else:
                st.warning("Enter at least a target, EV and a positive EBITDA.")
    if len(deals):
        show_d = deals[deal_cols + ["EV/EBITDA"]].copy()
        st.data_editor(
            show_d, key=deals_ed_key, hide_index=True, width="stretch", disabled=deal_cols[1:] + ["EV/EBITDA"],
            column_config={
                "Include": st.column_config.CheckboxColumn("✓", width="small"),
                "EV ($mm)": st.column_config.NumberColumn("EV ($mm)", format="localized"),
                "EBITDA ($mm)": st.column_config.NumberColumn("EBITDA ($mm)", format="localized"),
                "EV/EBITDA": st.column_config.NumberColumn("EV/EBITDA", format="%.1fx"),
            })
        r1, r2 = st.columns([3, 1])
        if deal_q:
            r1.caption(f"Included deals — 25th {deal_q['25th']:.1f}x · median {deal_q['Median']:.1f}x · "
                       f"75th {deal_q['75th']:.1f}x EV/EBITDA")
        if r2.button("Remove unticked deals", key=f"btn_rmdeals_{k}", width="stretch"):
            st.session_state[f"deals_{k}"] = deals.loc[deals["Include"], deal_cols].to_dict("records")
            st.session_state[f"dealver_{k}"] = deal_ver + 1
            st.rerun()
    else:
        st.caption("No deals yet. Add a few above, then choose “My deal list” at the top.")
