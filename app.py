"""Football Field Valuation Tool: DCF module.

Run locally:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dcf
import edgar

st.set_page_config(page_title="Football Field Valuation", page_icon="🏈", layout="wide")


# ---------- data ----------
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_company(ticker):
    return edgar.load_company(ticker)


@st.cache_data(ttl=15 * 60, show_spinner=False)
def get_market(ticker):
    return edgar.market_data(ticker)


def clip(x, lo, hi, fallback):
    if x is None or not np.isfinite(x):
        return fallback
    return float(min(max(x, lo), hi))


def safe_ratio(nums, dens):
    pairs = [(n, d) for n, d in zip(nums, dens) if n is not None and d not in (None, 0)]
    return np.mean([n / d for n, d in pairs]) if pairs else None


def suggested_defaults(co):
    """Starting assumptions based on the company's own history. The user can overwrite all of them."""
    h = [r for r in co["history"] if r["revenue"]]
    rev = [r["revenue"] for r in h]
    last3 = h[-3:]

    if len(rev) >= 2:
        n = min(3, len(rev) - 1)
        cagr = (rev[-1] / rev[-1 - n]) ** (1 / n) - 1
    else:
        cagr = None
    g0 = clip(cagr, -0.10, 0.30, 0.06)

    margin = clip(safe_ratio([h[-1]["ebit"]], [h[-1]["revenue"]]) if h else None, -0.5, 0.6, 0.15)
    tax = clip(safe_ratio([r["tax"] for r in last3], [r["pretax"] for r in last3]), 0.0, 0.35, 0.21)
    da = clip(safe_ratio([r["da"] for r in last3], [r["revenue"] for r in last3]), 0.0, 0.3, 0.04)
    capex = clip(safe_ratio([r["capex"] for r in last3], [r["revenue"] for r in last3]), 0.0, 0.4, 0.05)
    kd = clip((h[-1]["interest"] / co["debt"]) if h and h[-1]["interest"] and co["debt"] else None,
              0.02, 0.12, 0.055)
    return {
        "g0": g0, "g1": (g0 + 0.03) / 2,
        "m0": margin, "m1": margin,
        "tax": tax, "da": da, "capex": capex, "kd": kd,
    }


def pct_input(label, default, key, step=0.25, help=None, container=st):
    """Number box in % (type 8 for 8%), returns a decimal."""
    return container.number_input(label, value=round(default * 100, 2), step=step,
                                  format="%.2f", key=key, help=help) / 100


def fmt_mm(x):
    return "n/a" if x is None or not np.isfinite(x) else f"${x:,.0f}mm"


def fmt_px(x):
    return "n/a" if x is None or not np.isfinite(x) else f"${x:,.2f}"


# ---------- sidebar: company ----------
st.sidebar.title("🏈 Football Field")
ticker = st.sidebar.text_input("Ticker", value="AAPL").upper().strip()
manual = st.sidebar.toggle("Enter company data by hand", value=False,
                           help="Use this if the SEC pull fails or you want to value a private company.")

co, mkt, load_error = None, {}, None
if ticker and not manual:
    with st.spinner(f"Pulling {ticker} from SEC EDGAR..."):
        try:
            co = get_company(ticker)
        except Exception as e:
            load_error = str(e)
        mkt = get_market(ticker)

if load_error:
    st.sidebar.error(f"Couldn't pull {ticker} from EDGAR: {load_error}. Switch on manual entry instead.")

if co and co["history"]:
    d = suggested_defaults(co)
    last = co["history"][-1]
    base_rev_default = last["revenue"]
    name = co["name"]
else:
    d = suggested_defaults({"history": [], "debt": 0})
    base_rev_default = 10_000.0
    name = ticker or "Company"

k = ticker or "manual"  # widget keys change with the ticker so defaults reload

st.sidebar.subheader("Company data ($mm)")
st.sidebar.caption("Pulled from the latest 10-K / 10-Q. Edit anything that looks off.")
base_rev = st.sidebar.number_input("Base-year revenue", value=float(base_rev_default), step=100.0,
                                   format="%.0f", key=f"rev_{k}")
cash = st.sidebar.number_input("Cash", value=float(co["cash"]) if co else 1_000.0, step=100.0,
                               format="%.0f", key=f"cash_{k}")
debt = st.sidebar.number_input("Total debt", value=float(co["debt"]) if co else 2_000.0, step=100.0,
                               format="%.0f", key=f"debt_{k}")
shares = st.sidebar.number_input("Shares outstanding (mm)",
                                 value=float(co["shares"]) if co and co["shares"] else 500.0,
                                 step=1.0, format="%.1f", key=f"sh_{k}")
price = st.sidebar.number_input("Current share price", value=float(mkt.get("price") or 0.0), step=1.0,
                                format="%.2f", key=f"px_{k}", help="0 = hide the current price line")

# ---------- main: assumptions ----------
st.title(f"{name} — DCF Valuation")
if co and co.get("balance_sheet_date"):
    st.caption(f"SEC EDGAR · CIK {co['cik']} · balance sheet as of {co['balance_sheet_date']} · $ in millions")

st.subheader("Value drivers")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown("**Revenue**")
    years = st.number_input("Projection years", 3, 10, 5, key=f"yrs_{k}")
    g0 = pct_input("Growth — Year 1 (%)", d["g0"], f"g0_{k}")
    g1 = pct_input(f"Growth — Year {years} (%)", d["g1"], f"g1_{k}",
                   help="Growth fades in a straight line from Year 1 to the final year.")
with c2:
    st.markdown("**Profitability**")
    m0 = pct_input("EBIT margin — Year 1 (%)", d["m0"], f"m0_{k}")
    m1 = pct_input(f"EBIT margin — Year {years} (%)", d["m1"], f"m1_{k}")
    tax = pct_input("Tax rate (%)", d["tax"], f"tax_{k}", help="Default = 3-yr effective tax rate.")
with c3:
    st.markdown("**Reinvestment**")
    da_pct = pct_input("D&A (% of revenue)", d["da"], f"da_{k}")
    capex_pct = pct_input("CapEx (% of revenue)", d["capex"], f"cx_{k}")
    nwc_pct = pct_input("Change in NWC (% of Δ revenue)", 0.10, f"nwc_{k}")
with c4:
    st.markdown("**Terminal value**")
    tg = pct_input("Perpetuity growth rate (%)", 0.025, f"tg_{k}", step=0.1)
    exit_mult = st.number_input("Exit multiple (EV / EBITDA, x)", value=12.0, step=0.5, format="%.1f",
                                key=f"em_{k}")
    mid_year = st.checkbox("Mid-year convention", value=True, key=f"mid_{k}")

with st.expander("**WACC**", expanded=True):
    build = st.radio("WACC input", ["Build it (CAPM)", "Type it in"], horizontal=True, key=f"wm_{k}")
    if build == "Build it (CAPM)":
        w1, w2, w3, w4, w5 = st.columns(5)
        rf = pct_input("Risk-free rate (%)", 0.0425, f"rf_{k}", container=w1, help="10-yr Treasury yield")
        beta = w2.number_input("Beta", value=float(mkt.get("beta") or 1.0), step=0.05, format="%.2f",
                               key=f"beta_{k}")
        erp = pct_input("Equity risk premium (%)", 0.055, f"erp_{k}", container=w3)
        kd = pct_input("Pre-tax cost of debt / interest rate (%)", d["kd"], f"kd_{k}", container=w4,
                       help="Default = interest expense ÷ total debt")
        mcap = price * shares if price else max(base_rev * 2, 1.0)
        dw_default = debt / (debt + mcap) if (debt + mcap) else 0.0
        dw = pct_input("Debt weight (%)", dw_default, f"dw_{k}", container=w5,
                       help="Default = debt ÷ (debt + market cap)")
        ke = rf + beta * erp
        wacc = (1 - dw) * ke + dw * kd * (1 - tax)
        st.markdown(f"Cost of equity **{ke:.2%}** · after-tax cost of debt **{kd * (1 - tax):.2%}** · "
                    f"**WACC = {wacc:.2%}**")
    else:
        wacc = pct_input("WACC (%)", 0.09, f"wacc_{k}")

with st.sidebar.expander("Range settings", expanded=False):
    st.caption("The football field bars are the low and high of these sensitivity ranges.")
    wacc_w = pct_input("WACC ± (%)", 0.01, f"ww_{k}", step=0.25)
    tg_w = pct_input("Perpetuity growth ± (%)", 0.005, f"tgw_{k}", step=0.25)
    em_w = st.number_input("Exit multiple ± (x)", value=1.0, step=0.5, key=f"emw_{k}")

# ---------- model ----------
a = dcf.Assumptions(years=int(years), growth_start=g0, growth_end=g1, margin_start=m0, margin_end=m1,
                    tax_rate=tax, da_pct=da_pct, capex_pct=capex_pct, nwc_pct=nwc_pct,
                    wacc=wacc, terminal_growth=tg, exit_multiple=exit_mult, mid_year=mid_year)
net_debt = debt - cash
res = dcf.valuation(base_rev, a, net_debt, shares)
proj = res["projection"]

waccs = dcf.steps(wacc, wacc_w, 0.005)
tgs = dcf.steps(tg, tg_w, 0.0025)
ems = dcf.steps(exit_mult, em_w, 0.5)
sens_pg = dcf.sensitivity(base_rev, a, net_debt, shares, waccs, tgs, "perpetuity")
sens_em = dcf.sensitivity(base_rev, a, net_debt, shares, waccs, ems, "exit")

if wacc <= tg:
    st.error("WACC has to be higher than the perpetuity growth rate, or the perpetuity method breaks.")

# ---------- headline ----------
pg, ex = res["perpetuity"], res["exit"]
h1, h2, h3, h4 = st.columns(4)
h1.metric("Implied price — perpetuity", fmt_px(pg["per_share"]) if pg else "n/a",
          f"{pg['per_share'] / price - 1:+.1%} vs current" if pg and price else None)
h2.metric("Implied price — exit multiple", fmt_px(ex["per_share"]),
          f"{ex['per_share'] / price - 1:+.1%} vs current" if price else None)
h3.metric("Current price", fmt_px(price) if price else "n/a")
h4.metric("WACC", f"{wacc:.2%}")

tab_ff, tab_model, tab_sens, tab_hist = st.tabs(["🏈 Football field", "📊 DCF model", "🔢 Sensitivity", "📁 Historicals"])

# ---------- football field ----------
with tab_ff:
    bars = []  # (label, low, high, base)
    if mkt.get("low_52w") and mkt.get("high_52w"):
        bars.append(("52-Week Trading Range", mkt["low_52w"], mkt["high_52w"], None))
    em_vals = sens_em.values[np.isfinite(sens_em.values)]
    if em_vals.size:
        bars.append((f"DCF — Exit Multiple<br><sup>{ems[0]:.1f}x–{ems[-1]:.1f}x · WACC {waccs[0]:.1%}–{waccs[-1]:.1%}</sup>",
                     em_vals.min(), em_vals.max(), ex["per_share"]))
    pg_vals = sens_pg.values[np.isfinite(sens_pg.values)]
    if pg_vals.size:
        bars.append((f"DCF — Perpetuity Growth<br><sup>g {tgs[0]:.2%}–{tgs[-1]:.2%} · WACC {waccs[0]:.1%}–{waccs[-1]:.1%}</sup>",
                     pg_vals.min(), pg_vals.max(), pg["per_share"] if pg else None))

    fig = go.Figure()
    for label, lo, hi, base in bars:
        color = "#9aa5b1" if label.startswith("52-Week") else "#1f4e79"
        fig.add_trace(go.Bar(
            y=[label], x=[hi - lo], base=[lo], orientation="h", marker_color=color,
            width=0.5, showlegend=False,
            hovertemplate=f"Low {fmt_px(lo)}<br>High {fmt_px(hi)}<extra></extra>",
        ))
        fig.add_annotation(x=lo, y=label, text=fmt_px(lo), xanchor="right", showarrow=False, xshift=-6)
        fig.add_annotation(x=hi, y=label, text=fmt_px(hi), xanchor="left", showarrow=False, xshift=6)
        if base is not None and np.isfinite(base):
            fig.add_trace(go.Scatter(x=[base], y=[label], mode="markers", showlegend=False,
                                     marker=dict(symbol="line-ns", size=26, line=dict(width=3, color="white")),
                                     hovertemplate=f"Base case {fmt_px(base)}<extra></extra>"))
    if price:
        fig.add_vline(x=price, line_dash="dash", line_color="#c0392b",
                      annotation_text=f"Current {fmt_px(price)}", annotation_position="top")
    all_x = [v for b in bars for v in b[1:3]] + ([price] if price else [])
    if all_x:
        span = max(all_x) - min(all_x) or max(all_x) * 0.2
        fig.update_xaxes(range=[min(all_x) - span * 0.2, max(all_x) + span * 0.2])
    fig.update_layout(height=140 + 110 * len(bars), margin=dict(l=10, r=30, t=40, b=30),
                      xaxis_title="Implied share price ($)", plot_bgcolor="rgba(0,0,0,0)",
                      bargap=0.4)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.2)", tickprefix="$")
    st.plotly_chart(fig, width="stretch")
    st.caption("Bars show the low–high implied share price across the sensitivity ranges (set in the sidebar). "
               "White tick = base case. Comps and precedent transactions will be added as more bars.")

# ---------- model tab ----------
with tab_model:
    pct_rows = ["Revenue growth", "EBIT margin"]
    shown = proj.copy().astype(object)
    for r in proj.index:
        if r in pct_rows:
            shown.loc[r] = [f"{v:.1%}" for v in proj.loc[r]]
        elif r == "Discount period":
            shown.loc[r] = [f"{v:.1f}" for v in proj.loc[r]]
        elif r == "Discount factor":
            shown.loc[r] = [f"{v:.3f}" for v in proj.loc[r]]
        else:
            shown.loc[r] = [f"{v:,.0f}" for v in proj.loc[r]]
    st.markdown("**Unlevered free cash flow ($mm)**")
    st.dataframe(shown, width="stretch", height=36 * (len(shown) + 1) + 4)

    b1, b2 = st.columns(2)
    for col, title, r, extra in [
        (b1, "Perpetuity growth method", pg, ("Implied exit multiple", lambda v: f"{v:.1f}x", "implied_exit_multiple")),
        (b2, "Exit multiple method", ex, ("Implied perpetuity growth", lambda v: f"{v:.2%}", "implied_perpetuity_growth")),
    ]:
        with col:
            st.markdown(f"**{title}**")
            if r is None:
                st.warning("Not defined (WACC ≤ growth).")
                continue
            bridge = pd.DataFrame({"": [
                fmt_mm(res["sum_pv_fcf"]), fmt_mm(r["terminal_value"]), fmt_mm(r["pv_terminal_value"]),
                fmt_mm(r["enterprise_value"]), f"{r['tv_pct_of_ev']:.0%}", fmt_mm(-net_debt),
                fmt_mm(r["equity_value"]), f"{shares:,.1f}mm", fmt_px(r["per_share"]), extra[1](r[extra[2]]),
            ]}, index=["Sum of PV of FCF", "Terminal value", "PV of terminal value", "Enterprise value",
                       "TV as % of EV", "(-) Net debt", "Equity value", "Shares outstanding",
                       "Implied share price", extra[0]])
            st.table(bridge)

# ---------- sensitivity ----------
def sens_table(df, col_fmt):
    out = df.copy()
    out.index = [f"{w:.2%}" for w in df.index]
    out.columns = [col_fmt(c) for c in df.columns]
    styled = out.style.format(lambda v: fmt_px(v)).background_gradient(cmap="RdYlGn", axis=None)
    return styled


with tab_sens:
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Perpetuity growth** — rows: WACC, columns: terminal growth")
        st.dataframe(sens_table(sens_pg, lambda c: f"{c:.2%}"), width="stretch")
    with s2:
        st.markdown("**Exit multiple** — rows: WACC, columns: EV/EBITDA")
        st.dataframe(sens_table(sens_em, lambda c: f"{c:.1f}x"), width="stretch")

# ---------- historicals ----------
with tab_hist:
    if co and co["history"]:
        hdf = pd.DataFrame(co["history"]).set_index("fiscal_year_end").T
        hdf.index = ["Revenue", "EBIT", "D&A", "CapEx", "Income tax", "Pre-tax income", "Interest expense"]
        st.markdown("**From 10-K filings ($mm)** — blanks mean the company didn't report that tag")
        st.dataframe(hdf.map(lambda v: "" if v is None or pd.isna(v) else f"{v:,.0f}"), width="stretch")
    else:
        st.info("No SEC history loaded (manual mode).")
