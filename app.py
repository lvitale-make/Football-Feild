"""Football Field Valuation Tool: DCF module.

Run locally:  streamlit run app.py
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dcf
import edgar

st.set_page_config(page_title="Football Field | Valuation", page_icon="📈", layout="wide")

DEFAULT_RF = 0.0425     # used only if FRED and Yahoo are both unreachable
DEFAULT_TG = 0.025      # long-run nominal growth, about inflation + real GDP
DATA_VERSION = 6        # bump when edgar.py output changes, so old cached data isn't reused
NAVY, BLUE, GREY, INK, MUTED = "#0B3D91", "#5B8BD9", "#C3CCD9", "#14213D", "#6B7A90"
PCTL = {"25th": 0.25, "Median": 0.50, "75th": 0.75}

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
.ff-meta { color:#6B7A90; font-size:.9rem; margin:.3rem 0 1.4rem 0; }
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
</style>
""", unsafe_allow_html=True)


# ---------- data (cached) ----------
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_company(ticker, version=DATA_VERSION):
    return edgar.load_company(ticker)


class _Incomplete(Exception):
    """Raised inside a cached function so a partial / failed lookup isn't cached."""
    def __init__(self, value):
        self.value = value


@st.cache_data(ttl=15 * 60, show_spinner=False)
def _get_market(ticker, version=DATA_VERSION):
    out = edgar.market_data(ticker)
    if not out.get("industry_key"):
        raise _Incomplete(out)  # don't cache; try again on the next run
    return out


def get_market(ticker):
    try:
        return _get_market(ticker)
    except _Incomplete as e:
        return e.value


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_rf(version=DATA_VERSION):
    return edgar.risk_free_rate()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_erp(version=DATA_VERSION):
    return edgar.damodaran_erp()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_beta(ticker, version=DATA_VERSION):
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
def get_peer_table(tickers: tuple, version=DATA_VERSION):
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


def ss(key, default):
    """Value of a widget drawn further down the page (from the last run), else the default."""
    return st.session_state.get(key, default)


def ss_pct(key, default):
    return st.session_state[key] / 100 if key in st.session_state else default


def pct_box(label_, default, key, step=0.25, help=None, container=st):
    return container.number_input(label_, value=round(default * 100, 2), step=step, format="%.2f",
                                  key=key, help=help) / 100


def label(text, container=st):
    container.markdown(f"<div class='ff-label'>{text}</div>", unsafe_allow_html=True)


def build_table(rows):
    """rows: (name, value) or (name, value, 'tot') -> a clean two-column table."""
    html = "".join(f"<tr class='{r[2] if len(r) > 2 else ''}'><td>{r[0]}</td><td>{r[1]}</td></tr>" for r in rows)
    st.markdown(f"<table class='ff-build'>{html}</table>", unsafe_allow_html=True)


def reset_assumptions():
    """Forget every edited input (keeps the ticker), so all defaults come back."""
    for key in list(st.session_state.keys()):
        if key not in ("ticker", "manual"):
            del st.session_state[key]


# ---------- sidebar ----------
label("Company", st.sidebar)
ticker = st.sidebar.text_input("Ticker", value="AAPL", key="ticker").upper().strip()
manual = st.sidebar.toggle("Enter company data by hand", value=False, key="manual",
                           help="For private companies, or if the SEC pull fails.")
with st.sidebar.expander("Range settings"):
    st.caption("Perpetuity bar: WACC ± and growth ±. Exit bar: 25th–75th percentile of peers.")
    wacc_w = pct_box("WACC ± (%)", 0.01, "ww", step=0.25)
    tg_w = pct_box("Perpetuity growth ± (%)", 0.005, "tgw", step=0.25)
k = ticker or "manual"

# ---------- load ----------
co, mkt, err = None, {}, None
if ticker and not manual:
    with st.spinner(f"Pulling {ticker} from SEC EDGAR..."):
        try:
            co = get_company(ticker)
        except Exception as e:
            err = str(e)
        mkt = get_market(ticker)
if err:
    st.sidebar.error(f"Couldn't pull {ticker} from EDGAR: {err}. Turn on manual entry.")

hist = [r for r in (co["history"] if co else []) if r["revenue"]]
last = hist[-1] if hist else {}
last3 = hist[-3:]

# ---------- defaults grounded in the data ----------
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
src["m"] = f"FY{str(last.get('fiscal_year_end', ''))[:4]} actual (10-K)" if last else "Placeholder"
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

# WACC inputs and where each comes from
rf_live, rf_src, rf_date = (None, None, None) if manual else get_rf()
erp_val, erp_date, erp_live = get_erp()
beta_reg = {} if manual or not co else get_beta(ticker)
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

# Peers -> exit multiple (EV / EBITDA), closest in size within the same industry and sector
target_mcap = price * shares if price else None
auto_peers = []
if co and not manual:
    with st.spinner("Finding peers and pulling their financials from EDGAR..."):
        pool = tuple(get_peers(ticker, mkt.get("industry_key"), mkt.get("sector_key")))
        pool_df = get_peer_table(pool) if pool else pd.DataFrame()
    if "EV / EBITDA" in pool_df and "Market cap ($mm)" in pool_df:
        cand = pool_df.copy()
        cand["mult"] = pd.to_numeric(cand["EV / EBITDA"], errors="coerce")
        cand["mc"] = pd.to_numeric(cand["Market cap ($mm)"], errors="coerce")
        cand = cand[(cand["mult"] > 0) & (cand["mult"] < 75) & (cand["mc"] > 0)]
        if target_mcap and len(cand):
            cand["dist"] = np.abs(np.log(cand["mc"] / target_mcap))
            close = cand[cand["dist"] <= np.log(10)]
            cand = close if len(close) >= 3 else cand.nsmallest(5, "dist")
        auto_peers = list(cand.sort_values("mc", ascending=False)["Ticker"])[:8]
peer_list_default = ", ".join(auto_peers)
peer_text = ss(f"peers_{k}", peer_list_default)
peer_tickers = tuple(t.strip().upper() for t in peer_text.split(",") if t.strip())
peer_df = get_peer_table(peer_tickers) if peer_tickers else pd.DataFrame()
if "EV / EBITDA" in peer_df:
    valid = pd.to_numeric(peer_df["EV / EBITDA"], errors="coerce").dropna()
    valid = valid[(valid > 0) & (valid < 75)]
else:
    valid = pd.Series(dtype=float)
own_ebitda = ((last.get("ebit") or 0) + (last.get("da") or 0)) if last else 0
own_mult = ((price * shares + debt - cash) / own_ebitda) if price and own_ebitda > 0 else None

pctl = ss(f"pctl_{k}", "Median") or "Median"
if len(valid) >= 2:
    q = {p: float(valid.quantile(v)) for p, v in PCTL.items()}
    em_def = q[pctl]
    src["em"] = f"{pctl} of {len(valid)} peers (EDGAR)"
elif own_mult and 0 < own_mult < 75:
    q, em_def = None, own_mult
    src["em"] = f"{ticker}'s own current EV/EBITDA"
else:
    q, em_def, src["em"] = None, 12.0, "Placeholder — add peers"
em_def = round(em_def, 1)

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

# ---------- key assumptions ----------
hl, hr = st.columns([5, 1], vertical_alignment="bottom")
label("Key assumptions", hl)
hr.button("↺ Reset to defaults", on_click=reset_assumptions, width="stretch",
          help="Puts every assumption back to the value pulled from the data")
# Two rows of three, so each box is wide enough to keep its − / + buttons
c1, c2, c3 = st.columns(3)
c4, c5, c6 = st.columns(3)
g0 = pct_box("Revenue growth (%)", g0_def, f"g0_{k}", step=0.5, container=c1,
             help="Year 1 growth. It fades toward the terminal growth rate over the projection.")
c1.caption(src["g"])
m0 = pct_box("EBIT margin (%)", m_def, f"m0_{k}", step=0.5, container=c2)
c2.caption(src["m"])
wacc = pct_box("WACC (%)", capm_wacc, f"wacc_{k}_{capm_wacc:.5f}", step=0.25, container=c3)
c3.caption("Built in the WACC tab")
tg = pct_box("Terminal growth (%)", DEFAULT_TG, f"tg_{k}", step=0.25, container=c4)
c4.caption("Long-run inflation + real GDP")
exit_mult = c5.number_input("Exit multiple (EV/EBITDA)", value=em_def, step=0.5, format="%.1f",
                            key=f"em_{k}_{pctl}_{em_def}")
c5.caption(src["em"])
years = int(c6.number_input("Projection years", min_value=3, max_value=15, value=5, step=1, key=f"yrs_{k}"))
c6.caption("Years of projected FCF")

# advanced drivers (drawn in the Operating tab, read now)
g1_key, m1_key = f"g1_{k}_{g0:.4f}_{tg:.4f}", f"m1_{k}_{m0:.4f}"
g1 = ss_pct(g1_key, (g0 + tg) / 2)
m1 = ss_pct(m1_key, m0)
da_pct = ss_pct(f"da_{k}", da_def)
capex_pct = ss_pct(f"cx_{k}", capex_def)
nwc_pct = ss_pct(f"nwc_{k}", 0.10)
mid_year = ss(f"mid_{k}", True)

# ---------- model ----------
a = dcf.Assumptions(years=years, growth_start=g0, growth_end=g1, margin_start=m0, margin_end=m1,
                    tax_rate=tax, da_pct=da_pct, capex_pct=capex_pct, nwc_pct=nwc_pct, wacc=wacc,
                    terminal_growth=tg, exit_multiple=exit_mult, mid_year=mid_year)
net_debt = debt - cash
res = dcf.valuation(base_rev, a, net_debt, shares)
pg, ex = res["perpetuity"], res["exit"]
waccs = dcf.steps(wacc, wacc_w, 0.005)
tgs = dcf.steps(tg, tg_w, 0.0025)
ems = dcf.steps(exit_mult, 2.0, 0.5)
sens_pg = dcf.sensitivity(base_rev, a, net_debt, shares, waccs, tgs, "perpetuity")
sens_em = dcf.sensitivity(base_rev, a, net_debt, shares, waccs, ems, "exit")


def exit_value_at(mult):
    return dcf.valuation(base_rev, replace(a, exit_multiple=mult), net_debt, shares)["exit"]["per_share"]


if wacc <= tg:
    st.error("WACC has to be above terminal growth for the perpetuity method to work.")

# ---------- results ----------
label("Implied value per share")
h1, h2, h3 = st.columns(3)
h1.metric("Perpetuity growth method", fmt_px(pg["per_share"]) if pg else "n/a",
          f"{pg['per_share'] / price - 1:+.1%} vs current" if pg and price else None)
h2.metric("Exit multiple method", fmt_px(ex["per_share"]),
          f"{ex['per_share'] / price - 1:+.1%} vs current" if price else None)
h3.metric("Current price", fmt_px(price) if price else "n/a")

# ---------- football field ----------
# (label, sublabel, low, high, marker value, marker name, color)
bars = []
if mkt.get("low_52w") and mkt.get("high_52w"):
    bars.append(("52-Week Trading Range", "Low – high", mkt["low_52w"], mkt["high_52w"], None, None, GREY))
if q:
    bars.append(("DCF — Exit Multiple",
                 f"Peer EV/EBITDA 25th–75th: {q['25th']:.1f}x–{q['75th']:.1f}x",
                 exit_value_at(q["25th"]), exit_value_at(q["75th"]), exit_value_at(q["Median"]),
                 f"Median {q['Median']:.1f}x", NAVY))
else:
    v = sens_em.values[np.isfinite(sens_em.values)]
    if v.size:
        bars.append(("DCF — Exit Multiple", f"{ems[0]:.1f}x–{ems[-1]:.1f}x · WACC {waccs[0]:.1%}–{waccs[-1]:.1%}",
                     v.min(), v.max(), ex["per_share"], "Base", NAVY))
v = sens_pg.values[np.isfinite(sens_pg.values)]
if v.size:
    bars.append(("DCF — Perpetuity Growth",
                 f"g {tgs[0]:.2%}–{tgs[-1]:.2%} · WACC {waccs[0]:.1%}–{waccs[-1]:.1%}",
                 v.min(), v.max(), pg["per_share"] if pg else None, "Base case", BLUE))

# Pitchbook-style football field: numeric y-axis so rows, bands and median lines line up exactly
fig = go.Figure()
n_rows = len(bars)
H = 0.30  # half bar height
for i, (name_, sub, lo, hi, mark, mark_name, color) in enumerate(bars):
    if i % 2 == 0:  # alternating row shading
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
        # Median / base case: a thick line through the bar, labeled above
        fig.add_shape(type="line", x0=mark, x1=mark, y0=i - H - 0.06, y1=i + H + 0.06,
                      line=dict(color="#E0A100", width=5), layer="above")
        fig.add_annotation(x=mark, y=i + H + 0.06, yanchor="bottom", showarrow=False,
                           text=f"{mark_name}: <b>{fmt_px(mark)}</b>", font=dict(size=11, color=INK))
if price:
    fig.add_shape(type="line", x0=price, x1=price, y0=-0.5, y1=n_rows - 0.5,
                  line=dict(color="#B3122E", width=1.5, dash="dash"), layer="above")
    fig.add_annotation(x=price, y=n_rows - 0.5, yanchor="bottom", showarrow=False,
                       text=f"<b>Current: {fmt_px(price)}</b>", font=dict(size=11, color="#B3122E"))
xs = [x for b in bars for x in b[2:4]] + ([price] if price else [])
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
fig.update_layout(height=130 + 105 * n_rows, margin=dict(l=10, r=50, t=20, b=40), bargap=0,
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
            f"margin-top:-8px'>Source: {'; '.join(src_bits)}. Exit multiple bar spans the peer 25th–75th "
            f"percentile EV/EBITDA; perpetuity bar spans the WACC and terminal growth sensitivity.</div>",
            unsafe_allow_html=True)

# What the market is pricing in
if price:
    iw = dcf.implied_wacc(base_rev, a, net_debt, shares, price)
    ig = dcf.implied_terminal_growth(base_rev, a, net_debt, shares, price)
    im = dcf.implied_exit_multiple(base_rev, a, net_debt, shares, price)
    lines = []
    if iw is not None:
        lines.append(f"a **{iw:.2%} WACC** at your {tg:.1%} terminal growth")
    if ig is not None:
        lines.append(f"**{ig:.2%} growth forever** at your {wacc:.2%} WACC")
    if im is not None and im > 0:
        lines.append(f"a **{im:.1f}x** exit EV/EBITDA")
    if lines:
        st.info(f"**Reality check:** to justify today's {fmt_px(price)}, the market needs "
                + "; or ".join(lines) + ".")

# ---------- details ----------
st.divider()
tab_model, tab_sens, tab_peers, tab_ops, tab_hist = st.tabs(
    ["📊 DCF model", "🔢 Sensitivity", "🔎 Peers", "⚙️ Operating & company data", "📁 Historicals"])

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
            (b1, "Perpetuity growth method", pg, "Implied EV/EBITDA", lambda r: f"{r['implied_exit_multiple']:.1f}x"),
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
            e2.number_input("Beta", value=beta_def, step=0.05, format="%.2f", key=f"beta_{k}")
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
                       + ("" if abs(capm_wacc - wacc) < 5e-5 else
                          f" You've overridden WACC to {wacc:.2%} on the main screen."))

    with sub_tv:
        t1, t2 = st.columns(2, gap="large")
        with t1, st.container(border=True):
            st.markdown("**Perpetuity growth (Gordon)**")
            if pg:
                build_table([
                    ("Final-year FCF", fmt_mm(res["projection"].loc["Unlevered FCF"].iloc[-1])),
                    ("× (1 + terminal growth)", f"{1 + tg:.4f}"),
                    ("FCF in year N+1", fmt_mm(pg["terminal_fcf"])),
                    ("÷ (WACC − g)", f"{wacc - tg:.2%}"),
                    ("Terminal value", fmt_mm(pg["terminal_value"]), "tot"),
                    ("PV of terminal value", fmt_mm(pg["pv_terminal_value"])),
                    ("Implied EV/EBITDA", f"{pg['implied_exit_multiple']:.1f}x"),
                ])
            st.caption("Terminal growth is set on the main screen.")
        with t2, st.container(border=True):
            st.markdown("**Exit multiple (EV/EBITDA)**")
            st.segmented_control("Peer multiple", list(PCTL), default="Median", key=f"pctl_{k}")
            if q:
                st.caption(f"Peers: 25th {q['25th']:.1f}x · median {q['Median']:.1f}x · 75th {q['75th']:.1f}x")
            build_table([
                ("Final-year EBITDA", fmt_mm(res["projection"].loc["EBITDA"].iloc[-1])),
                ("× Exit multiple", f"{exit_mult:.1f}x"),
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
    s1, s2 = st.columns(2)
    s1.markdown("**Perpetuity growth** — rows WACC, columns terminal growth")
    s1.dataframe(sens_table(sens_pg, lambda c: f"{c:.2%}"), width="stretch")
    s2.markdown("**Exit multiple** — rows WACC, columns EV/EBITDA")
    s2.dataframe(sens_table(sens_em, lambda c: f"{c:.1f}x"), width="stretch")

with tab_peers:
    st.text_input("Peer tickers (comma-separated — edit to change the comp set)", value=peer_list_default,
                  key=f"peers_{k}")
    st.caption("Picked automatically: largest companies in the same industry and sector, kept only if "
               "they're within 10x of this company's market cap.")
    if len(peer_df):
        show = peer_df.drop(columns=[c for c in ["EBIT ($mm)", "EV / EBIT"] if c in peer_df]).copy()
        for c in ["Market cap ($mm)", "EV ($mm)", "Revenue ($mm)", "EBITDA ($mm)"]:
            if c in show:
                show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:,.0f}")
        for c in ["EV / Revenue", "EV / EBITDA"]:
            if c in show:
                show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.1f}x")
        st.dataframe(show, width="stretch", hide_index=True)
        if q:
            st.caption(f"EV/EBITDA: 25th {q['25th']:.1f}x · median {q['Median']:.1f}x · 75th {q['75th']:.1f}x. "
                       "EV = market cap + debt − cash & investments, from each company's latest 10-K / 10-Q."
                       + (f" {ticker} itself trades at {own_mult:.1f}x." if own_mult else ""))
    else:
        st.caption("No peers found automatically. Type some tickers above.")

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
    a4.checkbox("Mid-year convention", value=True, key=f"mid_{k}")
    label("Company data — SEC filings ($mm)")
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.number_input("Base-year revenue", value=float(rev_def), step=100.0, format="%.0f", key=f"rev_{k}")
    b2.number_input("Cash & investments", value=float(cash_def), step=100.0, format="%.0f", key=f"cash_{k}",
                    help="Cash + marketable securities (current and long-term)")
    b3.number_input("Total debt", value=float(debt_def), step=100.0, format="%.0f", key=f"debt_{k}")
    b4.number_input("Shares outstanding (mm)", value=float(shares_def), step=1.0, format="%.1f", key=f"sh_{k}")
    b5.number_input("Share price", value=price_def, step=1.0, format="%.2f", key=f"px_{k}")

with tab_hist:
    if hist:
        hdf = pd.DataFrame(co["history"]).set_index("fiscal_year_end").T
        hdf.index = ["Revenue", "EBIT", "D&A", "CapEx", "Income tax", "Pre-tax income", "Interest expense"]
        st.caption("From 10-K filings ($mm). Blank = the company didn't report that line.")
        st.dataframe(hdf.map(lambda x: "" if x is None or pd.isna(x) else f"{x:,.0f}"), width="stretch")
    else:
        st.info("No SEC history loaded.")
