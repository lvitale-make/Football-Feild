"""Football Field Valuation Tool: DCF module.

Run locally:  streamlit run app.py
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dcf
import edgar

st.set_page_config(page_title="Football Field | Valuation", page_icon="📈", layout="wide")

NAVY, BLUE, GREY = "#0B3D91", "#4A7BD0", "#B8C2D1"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput, .stNumberInput, button, input {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* top bar */
.ff-bar { display:flex; justify-content:space-between; align-items:center;
          border-bottom:1px solid #E3E8EF; padding:0 0 .7rem 0; margin-bottom:1.2rem; }
.ff-brand { font-weight:700; font-size:1.05rem; color:#0B3D91; letter-spacing:.02em; }
.ff-brand span { color:#14213D; font-weight:500; }
.ff-tag { font-size:.78rem; color:#6B7A90; }

/* company header */
.ff-co { font-size:2.1rem !important; font-weight:700; color:#14213D; margin:0; line-height:1.2; }
.ff-meta { color:#6B7A90; font-size:.9rem; margin:.3rem 0 1.6rem 0; }
.ff-meta b { color:#14213D; }

/* section labels */
.ff-label { text-transform:uppercase; font-size:.72rem; font-weight:600; letter-spacing:.08em;
            color:#6B7A90; margin:.4rem 0 .5rem 0; }

/* metric cards */
div[data-testid="stMetric"] { background:#F7F9FC; border:1px solid #E3E8EF; border-radius:10px;
                              padding:14px 18px; }
div[data-testid="stMetricLabel"] p { font-size:.78rem; color:#6B7A90; text-transform:uppercase;
                                     letter-spacing:.05em; font-weight:600; }
div[data-testid="stMetricValue"] { font-weight:700; color:#14213D; }

/* inputs */
div[data-testid="stNumberInput"] input { font-weight:600; }
[data-testid="stCaptionContainer"] { color:#7A889C; }

/* sidebar */
section[data-testid="stSidebar"] { background:#F7F9FC; border-right:1px solid #E3E8EF; }

/* tabs */
button[data-baseweb="tab"] p { font-weight:600; }
div[data-testid="stAlert"] { border-radius:10px; }
</style>
""", unsafe_allow_html=True)

DEFAULT_ERP = 0.05      # equity risk premium, roughly in line with Damodaran's implied ERP
DEFAULT_RF = 0.0425     # used only if the live 10-yr Treasury yield can't be fetched
DEFAULT_TG = 0.025      # long-run nominal growth, about inflation + real GDP
DATA_VERSION = 4        # bump when edgar.py output changes, so old cached data isn't reused


# ---------- data (cached) ----------
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_company(ticker, version=DATA_VERSION):
    return edgar.load_company(ticker)


@st.cache_data(ttl=15 * 60, show_spinner=False)
def get_market(ticker, version=DATA_VERSION):
    return edgar.market_data(ticker)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_rf():
    return edgar.risk_free_rate()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_peers(ticker, industry_key, sector_key):
    return edgar.find_peers(ticker, industry_key, sector_key)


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
    """Same, for % boxes (stored as 8.0 for 8%)."""
    return st.session_state[key] / 100 if key in st.session_state else default


def pct_box(label, default, key, step=0.25, help=None, container=st):
    return container.number_input(label, value=round(default * 100, 2), step=step, format="%.2f",
                                  key=key, help=help) / 100


# ---------- sidebar ----------
st.sidebar.markdown("<div class='ff-label'>Company</div>", unsafe_allow_html=True)
ticker = st.sidebar.text_input("Ticker", value="AAPL").upper().strip()
manual = st.sidebar.toggle("Enter company data by hand", value=False,
                           help="For private companies, or if the SEC pull fails.")
with st.sidebar.expander("Range settings"):
    st.caption("Each football field bar runs from the low to the high of these ranges.")
    wacc_w = pct_box("WACC ± (%)", 0.01, "ww", step=0.25)
    tg_w = pct_box("Perpetuity growth ± (%)", 0.005, "tgw", step=0.25)
    em_w = st.number_input("Exit multiple ± (x)", value=2.0, step=0.5, key="emw")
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
src = {}  # where each default came from, shown under its input

if mkt.get("growth_y1") is not None:
    g0_def = clip(mkt["growth_y1"], -0.3, 0.6, 0.06)
    src["g"] = "Analyst consensus, current fiscal year"
elif len(hist) >= 2:
    n = min(3, len(hist) - 1)
    g0_def = clip((hist[-1]["revenue"] / hist[-1 - n]["revenue"]) ** (1 / n) - 1, -0.1, 0.4, 0.06)
    src["g"] = f"{n}-yr historical revenue CAGR"
else:
    g0_def, src["g"] = 0.06, "Placeholder"

m_def = clip(last["ebit"] / last["revenue"] if last and last.get("ebit") is not None else None,
             -0.5, 0.7, 0.15)
src["m"] = f"FY{str(last.get('fiscal_year_end', ''))[:4]} actual" if last else "Placeholder"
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

kd_def = clip(last["interest"] / debt, 0.02, 0.12, 0.055) if last.get("interest") and debt else 0.055
rf_live = None if manual else get_rf()
mcap = price * shares if price else base_rev * 2
dw_def = debt / (debt + mcap) if debt + mcap else 0.0
beta_def = float(mkt.get("beta") or 1.0)

# WACC pieces live in an expander lower down; read them here
rf = ss_pct(f"rf_{k}", rf_live or DEFAULT_RF)
beta = ss(f"beta_{k}", beta_def)
erp = ss_pct(f"erp_{k}", DEFAULT_ERP)
kd = ss_pct(f"kd_{k}", kd_def)
dw = ss_pct(f"dw_{k}", dw_def)
tax = ss_pct(f"tax_{k}", tax_def)
prem = ss_pct(f"prem_{k}", 0.0)
ke_capm = rf + beta * erp + prem
ke = ss_pct(f"keo_{k}", ke_capm) if ss(f"keo_on_{k}", False) else ke_capm
capm_wacc = (1 - dw) * ke + dw * kd * (1 - tax)

# Terminal value settings (drawn in the DCF model tab, read now)
exit_metric = ss(f"exitm_{k}", "EBITDA") or "EBITDA"
mult_col = {"EBITDA": "EV / EBITDA", "EBIT": "EV / EBIT", "Revenue": "EV / Revenue"}[exit_metric]
mult_cap = 30 if exit_metric == "Revenue" else 75
gordon_basis = ss(f"gb_{k}", "Last-year FCF × (1+g)")
ronic = ss_pct(f"ronic_{k}", 0.20)
tv_mid = ss(f"tvmid_{k}", False)

# Peers -> exit multiple
# Candidates come from the same industry and sector; keep the ones closest in size to the target,
# so a $3T company isn't comped against $300M ones.
target_mcap = price * shares if price else None
auto_peers, pool_df = [], pd.DataFrame()
if co and not manual:
    with st.spinner("Finding peers and pulling their financials from EDGAR..."):
        pool = tuple(get_peers(ticker, mkt.get("industry_key"), mkt.get("sector_key")))
        if pool:
            pool_df = get_peer_table(pool)
    if "EV / EBITDA" in pool_df and "Market cap ($mm)" in pool_df:
        cand = pool_df.copy()
        cand["mult"] = pd.to_numeric(cand["EV / EBITDA"], errors="coerce")
        cand["mc"] = pd.to_numeric(cand["Market cap ($mm)"], errors="coerce")
        cand = cand[(cand["mult"] > 0) & (cand["mult"] < 75) & (cand["mc"] > 0)]
        if target_mcap and len(cand):
            cand["dist"] = np.abs(np.log(cand["mc"] / target_mcap))
            close = cand[cand["dist"] <= np.log(10)]  # within 10x of the target's size
            cand = close if len(close) >= 3 else cand.nsmallest(5, "dist")
        auto_peers = list(cand.sort_values("mc", ascending=False)["Ticker"])[:8]
peer_list_default = ", ".join(auto_peers)
peer_text = ss(f"peers_{k}", peer_list_default)
peer_tickers = tuple(t.strip().upper() for t in peer_text.split(",") if t.strip())
peer_df = pd.DataFrame()
if peer_tickers:
    with st.spinner(f"Pulling {len(peer_tickers)} peers from EDGAR..."):
        peer_df = get_peer_table(peer_tickers)
if mult_col in peer_df:
    valid = pd.to_numeric(peer_df[mult_col], errors="coerce").dropna()
    valid = valid[(valid > 0) & (valid < mult_cap)]
else:
    valid = pd.Series(dtype=float)
own_metric = {"EBITDA": (last.get("ebit") or 0) + (last.get("da") or 0),
              "EBIT": last.get("ebit") or 0, "Revenue": last.get("revenue") or 0}[exit_metric] if last else 0
own_mult = ((price * shares + debt - cash) / own_metric) if price and own_metric > 0 else None
if len(valid) >= 2:
    em_def = float(valid.median())
    src["em"] = f"Median of {len(valid)} peers (EDGAR)"
elif own_mult and 0 < own_mult < mult_cap:
    em_def = own_mult
    src["em"] = f"{ticker}'s own current {mult_col}"
else:
    em_def, src["em"] = 12.0, "Placeholder — add peers below"
em_def = round(em_def * 10) / 10 if exit_metric == "Revenue" else round(em_def * 2) / 2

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
st.markdown(f"<div class='ff-co'>{name} <span style='color:#6B7A90;font-weight:500;font-size:1.1rem'>"
            f"{ticker if co else ''}</span></div><div class='ff-meta'>{' &nbsp;·&nbsp; '.join(bits)}</div>",
            unsafe_allow_html=True)

# ---------- the five inputs that matter ----------
st.markdown("<div class='ff-label'>Key assumptions</div>", unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns(5)
g0 = pct_box("Revenue growth (%)", g0_def, f"g0_{k}", container=c1,
             help="Year 1 growth. It fades toward the terminal growth rate over the projection.")
c1.caption(src["g"])
m0 = pct_box("EBIT margin (%)", m_def, f"m0_{k}", container=c2)
c2.caption(src["m"])
# The key includes the CAPM result, so this box follows the WACC build until you type over it
wacc = pct_box("WACC (%)", capm_wacc, f"wacc_{k}_{capm_wacc:.5f}", step=0.1, container=c3)
c3.caption("Cost of equity typed in" if ss(f"keo_on_{k}", False)
           else f"CAPM: {rf:.2%} + {beta:.2f}β × {erp:.1%} ERP" + (f" + {prem:.1%}" if prem else ""))
tg = pct_box("Terminal growth (%)", DEFAULT_TG, f"tg_{k}", step=0.1, container=c4)
c4.caption("Long-run inflation + real GDP")
exit_mult = c5.number_input(f"Exit multiple ({mult_col.replace(' ', '')})", value=em_def,
                            step=0.1 if exit_metric == "Revenue" else 0.5, format="%.1f",
                            key=f"em_{k}_{exit_metric}_{em_def}")
c5.caption(src["em"])

# advanced drivers (drawn later, read now)
years = int(ss(f"yrs_{k}", 5))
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
                    terminal_growth=tg, exit_multiple=exit_mult, mid_year=mid_year,
                    gordon_basis={"Last-year FCF × (1+g)": "last_fcf", "Normalized (CapEx = D&A)": "normalized",
                                  "Value driver (g / RONIC)": "value_driver"}[gordon_basis],
                    ronic=ronic, tv_mid_year=tv_mid, exit_metric=exit_metric)
net_debt = debt - cash
res = dcf.valuation(base_rev, a, net_debt, shares)
pg, ex = res["perpetuity"], res["exit"]
waccs = dcf.steps(wacc, wacc_w, 0.005)
tgs = dcf.steps(tg, tg_w, 0.0025)
ems = dcf.steps(exit_mult, em_w, 0.5) if exit_metric != "Revenue" else dcf.steps(exit_mult, em_w / 4, 0.25)
sens_pg = dcf.sensitivity(base_rev, a, net_debt, shares, waccs, tgs, "perpetuity")
sens_em = dcf.sensitivity(base_rev, a, net_debt, shares, waccs, ems, "exit")

if wacc <= tg:
    st.error("WACC has to be above terminal growth for the perpetuity method to work.")

# ---------- results ----------
st.markdown("<div class='ff-label' style='margin-top:1rem'>Implied value per share</div>",
            unsafe_allow_html=True)
h1, h2, h3 = st.columns(3)
h1.metric("Perpetuity growth method", fmt_px(pg["per_share"]) if pg else "n/a",
          f"{pg['per_share'] / price - 1:+.1%} vs current" if pg and price else None)
h2.metric("Exit multiple method", fmt_px(ex["per_share"]),
          f"{ex['per_share'] / price - 1:+.1%} vs current" if price else None)
h3.metric("Current price", fmt_px(price) if price else "n/a")

bars = []
if mkt.get("low_52w") and mkt.get("high_52w"):
    bars.append(("52-Week Range", mkt["low_52w"], mkt["high_52w"], None, GREY))
v = sens_em.values[np.isfinite(sens_em.values)]
if v.size:
    bars.append((f"DCF — Exit Multiple<br><sup>{ems[0]:.1f}x–{ems[-1]:.1f}x {exit_metric} · WACC {waccs[0]:.1%}–{waccs[-1]:.1%}</sup>",
                 v.min(), v.max(), ex["per_share"], NAVY))
v = sens_pg.values[np.isfinite(sens_pg.values)]
if v.size:
    bars.append((f"DCF — Perpetuity Growth<br><sup>g {tgs[0]:.2%}–{tgs[-1]:.2%} · WACC {waccs[0]:.1%}–{waccs[-1]:.1%}</sup>",
                 v.min(), v.max(), pg["per_share"] if pg else None, BLUE))

fig = go.Figure()
for label, lo, hi, base, color in bars:
    fig.add_trace(go.Bar(y=[label], x=[hi - lo], base=[lo], orientation="h", marker_color=color,
                         width=0.55, showlegend=False,
                         hovertemplate=f"Low {fmt_px(lo)}<br>High {fmt_px(hi)}<extra></extra>"))
    fig.add_annotation(x=lo, y=label, text=fmt_px(lo), xanchor="right", showarrow=False, xshift=-6)
    fig.add_annotation(x=hi, y=label, text=fmt_px(hi), xanchor="left", showarrow=False, xshift=6)
    if base is not None and np.isfinite(base):
        fig.add_trace(go.Scatter(x=[base], y=[label], mode="markers", showlegend=False,
                                 marker=dict(symbol="line-ns", size=28, line=dict(width=3, color="white")),
                                 hovertemplate=f"Base case {fmt_px(base)}<extra></extra>"))
if price:
    fig.add_vline(x=price, line_dash="dash", line_color="#C8102E",
                  annotation_text=f"Current {fmt_px(price)}", annotation_position="top")
xs = [x for b in bars for x in b[1:3]] + ([price] if price else [])
if xs:
    span = (max(xs) - min(xs)) or max(xs) * 0.2
    fig.update_xaxes(range=[min(xs) - span * 0.22, max(xs) + span * 0.22])
fig.update_layout(height=120 + 105 * len(bars), margin=dict(l=10, r=30, t=50, b=30),
                  xaxis_title="Implied share price ($)", plot_bgcolor="white", paper_bgcolor="white",
                  bargap=0.4, font=dict(family="Inter, sans-serif", color="#14213D", size=12),
                  title=dict(text="Valuation summary — football field", x=0, font=dict(size=14)))
fig.update_xaxes(showgrid=True, gridcolor="#EEF1F5", tickprefix="$", zeroline=False, linecolor="#D5DCE6")
fig.update_yaxes(linecolor="#D5DCE6")
st.plotly_chart(fig, width="stretch")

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
        lines.append(f"a **{im:.1f}x** exit {mult_col}")
    if lines:
        st.info(f"**Reality check:** to justify today's {fmt_px(price)}, the market needs "
                + "; or ".join(lines) + ".")

# ---------- details ----------
st.divider()
tab_model, tab_sens, tab_peers, tab_ops, tab_hist = st.tabs(
    ["📊 DCF model", "🔢 Sensitivity", "🔎 Peers", "⚙️ Operating & company data", "📁 Historicals"])

with tab_model:
    sub_model, sub_wacc, sub_tv = st.tabs(["Projection", "WACC", "Terminal value"])

    # WACC
    with sub_wacc, st.container(border=True):
        st.latex(r"\small \text{WACC}=\tfrac{E}{V}\,K_e+\tfrac{D}{V}\,K_d\,(1-t)")
        st.latex(r"\small K_e=R_f+\beta\times\text{ERP}+\text{premium}")
        r1 = st.columns(3)
        pct_box("Risk-free (%)", rf_live or DEFAULT_RF, f"rf_{k}", container=r1[0],
                help="Live 10-yr Treasury yield" if rf_live else "Live yield unavailable; default used")
        r1[1].number_input("Beta", value=beta_def, step=0.05, format="%.2f", key=f"beta_{k}",
                           help="5-yr monthly beta, Yahoo Finance")
        pct_box("ERP (%)", DEFAULT_ERP, f"erp_{k}", container=r1[2], help="Equity risk premium")
        r2 = st.columns(3)
        pct_box("Premium (%)", 0.0, f"prem_{k}", container=r2[0], help="Size or company-specific premium")
        pct_box("Pre-tax Kd (%)", kd_def, f"kd_{k}", container=r2[1], help="Interest expense ÷ total debt")
        pct_box("D / V (%)", dw_def, f"dw_{k}", container=r2[2], help="Debt ÷ (debt + market cap)")
        o1, o2 = st.columns([1, 1])
        o1.toggle("Type cost of equity directly", key=f"keo_on_{k}")
        if ss(f"keo_on_{k}", False):
            pct_box("Cost of equity (%)", ke_capm, f"keo_{k}", container=o2)
        st.caption(f"Ke **{ke:.2%}** · after-tax Kd **{kd * (1 - tax):.2%}** · E/V {1 - dw:.0%} · "
                   f"**WACC {capm_wacc:.2%}**" + ("" if abs(capm_wacc - wacc) < 1e-6 else
                                                 f" (you've typed {wacc:.2%} on the main screen)"))

    # Terminal value
    with sub_tv, st.container(border=True):
        st.latex(r"\small \text{Gordon: } TV=\frac{FCF_{N+1}}{\text{WACC}-g}")
        st.latex(r"\small \text{Exit: } TV=\text{Metric}_N\times\text{Multiple}")
        st.selectbox("Gordon FCF basis", ["Last-year FCF × (1+g)", "Normalized (CapEx = D&A)",
                                          "Value driver (g / RONIC)"], key=f"gb_{k}",
                     help="Last-year: grows final-year FCF. Normalized: steady state, CapEx equals D&A. "
                          "Value driver: FCF = NOPAT × (1 − g / RONIC).")
        t1, t2 = st.columns(2)
        if gordon_basis.startswith("Value driver"):
            pct_box("RONIC (%)", 0.20, f"ronic_{k}", container=t1, help="Return on new invested capital")
        t2.toggle("Mid-year TV discount", key=f"tvmid_{k}",
                  help="Discount the perpetuity TV at N − 0.5 instead of N")
        st.segmented_control("Exit metric", ["EBITDA", "EBIT", "Revenue"], default="EBITDA",
                             key=f"exitm_{k}")
        if pg:
            st.caption(f"Gordon TV **{fmt_mm(pg['terminal_value'])}** on FCF(N+1) {fmt_mm(pg['terminal_fcf'])} · "
                       f"Exit TV **{fmt_mm(ex['terminal_value'])}** · terminal growth and multiple are on the "
                       "main screen")

    with sub_model:
        proj = res["projection"]
        shown = proj.copy().astype(object)
        for r in proj.index:
            fmt = {"Revenue growth": "{:.1%}", "EBIT margin": "{:.1%}", "Discount period": "{:.1f}",
                   "Discount factor": "{:.3f}"}.get(r, "{:,.0f}")
            shown.loc[r] = [fmt.format(x) for x in proj.loc[r]]
        st.dataframe(shown, width="stretch", height=36 * (len(shown) + 1) + 4)

        b1, b2 = st.columns(2)
        for col, name, r, lbl, val in [
            (b1, "Perpetuity growth method", pg, "Implied EV/EBITDA",
             lambda r: f"{r['implied_exit_multiple']:.1f}x"),
            (b2, "Exit multiple method", ex, "Implied perpetuity growth",
             lambda r: f"{r['implied_perpetuity_growth']:.2%}"),
        ]:
            with col:
                st.markdown(f"**{name}**")
                if r is None:
                    st.warning("Not defined (WACC ≤ growth).")
                    continue
                st.table(pd.DataFrame({"": [
                    fmt_mm(res["sum_pv_fcf"]), fmt_mm(r["pv_terminal_value"]), fmt_mm(r["enterprise_value"]),
                    f"{r['tv_pct_of_ev']:.0%}", fmt_mm(-net_debt), fmt_mm(r["equity_value"]),
                    fmt_px(r["per_share"]), val(r)]},
                    index=["PV of FCF", "PV of terminal value", "Enterprise value", "TV % of EV",
                           "(+) Net cash / (−) net debt", "Equity value", "Implied share price", lbl]))


def sens_table(df, col_fmt):
    out = df.copy()
    out.index = [f"{w:.2%}" for w in df.index]
    out.columns = [col_fmt(c) for c in df.columns]
    return out.style.format(fmt_px).background_gradient(cmap="RdYlGn", axis=None)


with tab_sens:
    s1, s2 = st.columns(2)
    s1.markdown("**Perpetuity growth** — rows WACC, columns terminal growth")
    s1.dataframe(sens_table(sens_pg, lambda c: f"{c:.2%}"), width="stretch")
    s2.markdown(f"**Exit multiple** — rows WACC, columns {mult_col}")
    s2.dataframe(sens_table(sens_em, lambda c: f"{c:.1f}x"), width="stretch")

with tab_peers:
    st.text_input("Peer tickers (comma-separated — edit to change the comp set)", value=peer_list_default,
                  key=f"peers_{k}")
    st.caption("Picked automatically: largest companies in the same industry and sector, kept only if "
               "they're within 10x of this company's market cap.")
    if len(peer_df):
        show = peer_df.copy()
        for c in ["Market cap ($mm)", "EV ($mm)", "Revenue ($mm)", "EBITDA ($mm)", "EBIT ($mm)"]:
            if c in show:
                show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:,.0f}")
        for c in ["EV / Revenue", "EV / EBITDA", "EV / EBIT"]:
            if c in show:
                show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.1f}x")
        st.dataframe(show, width="stretch", hide_index=True)
        if len(valid):
            st.caption(f"{mult_col}: median {valid.median():.1f}x · 25th pct {valid.quantile(.25):.1f}x · "
                       f"75th pct {valid.quantile(.75):.1f}x. EV = market cap + debt − cash & investments, "
                       "from each company's latest 10-K / 10-Q."
                       + (f" {ticker} itself trades at {own_mult:.1f}x." if own_mult else ""))
    else:
        st.caption("No peers found automatically. Type some tickers above.")

with tab_ops:
    st.markdown("**Operating assumptions** — pre-filled from filings")
    a1, a2, a3, a4 = st.columns(4)
    a1.number_input("Projection years", 3, 10, 5, key=f"yrs_{k}")
    pct_box("Final-year revenue growth (%)", (g0 + tg) / 2, g1_key, container=a1,
            help="Growth fades in a straight line from Year 1 to this.")
    pct_box("Final-year EBIT margin (%)", m0, m1_key, container=a2)
    pct_box("Tax rate (%)", tax_def, f"tax_{k}", container=a2, help="3-yr effective tax rate")
    pct_box("D&A (% of revenue)", da_def, f"da_{k}", container=a3, help="3-yr average")
    pct_box("CapEx (% of revenue)", capex_def, f"cx_{k}", container=a3, help="3-yr average")
    pct_box("Change in NWC (% of Δ revenue)", 0.10, f"nwc_{k}", container=a4)
    a4.checkbox("Mid-year convention", value=True, key=f"mid_{k}")
    st.markdown("**Company data** — from SEC filings ($mm)")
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
