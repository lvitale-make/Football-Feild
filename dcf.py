"""DCF math. No Streamlit code in here, so the model can be tested on its own.

All money values are in the same unit as base_revenue (the app uses $ millions).
Percentages are decimals (0.08 = 8%).
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass
class Assumptions:
    years: int = 5
    growth_start: float = 0.08        # revenue growth in year 1
    growth_end: float = 0.04          # revenue growth in final year (linear fade)
    margin_start: float = 0.25        # EBITDA margin in year 1
    margin_end: float = 0.25          # EBITDA margin in final year
    tax_rate: float = 0.21
    da_pct: float = 0.04              # D&A as % of revenue
    capex_pct: float = 0.05           # CapEx as % of revenue
    nwc_pct: float = 0.10             # change in NWC as % of change in revenue
    wacc: float = 0.09
    terminal_growth: float = 0.025
    exit_multiple: float = 12.0       # EV / metric applied to the final-year metric
    mid_year: bool = True
    # Terminal value settings
    gordon_basis: str = "last_fcf"    # "last_fcf" | "normalized" | "value_driver"
    ronic: float = 0.20               # return on new invested capital (value driver formula)
    tv_mid_year: bool = False         # discount the perpetuity TV at N - 0.5 instead of N
    exit_metric: str = "EBITDA"       # "EBITDA" | "EBIT" | "Revenue"


def fade(start: float, end: float, n: int) -> np.ndarray:
    """Straight-line path from start to end over n years."""
    if n == 1:
        return np.array([start])
    return np.linspace(start, end, n)


def project(base_revenue: float, a: Assumptions) -> pd.DataFrame:
    """Build the unlevered free cash flow projection. One column per year."""
    growth = fade(a.growth_start, a.growth_end, a.years)
    margin = fade(a.margin_start, a.margin_end, a.years)

    revenue, prev = [], base_revenue
    for g in growth:
        prev = prev * (1 + g)
        revenue.append(prev)
    revenue = np.array(revenue)
    prior_rev = np.concatenate([[base_revenue], revenue[:-1]])

    ebitda = revenue * margin
    da = revenue * a.da_pct
    ebit = ebitda - da
    taxes = ebit * a.tax_rate
    nopat = ebit - taxes
    capex = revenue * a.capex_pct
    delta_nwc = (revenue - prior_rev) * a.nwc_pct
    ufcf = nopat + da - capex - delta_nwc

    periods = np.arange(1, a.years + 1) - (0.5 if a.mid_year else 0.0)
    discount = 1 / (1 + a.wacc) ** periods
    pv_ufcf = ufcf * discount

    rows = {
        "Revenue": revenue,
        "Revenue growth": growth,
        "EBITDA": ebitda,
        "EBITDA margin": margin,
        "(-) D&A": -da,
        "EBIT": ebit,
        "Taxes": -taxes,
        "NOPAT": nopat,
        "(+) D&A": da,
        "(-) CapEx": -capex,
        "(-) Change in NWC": -delta_nwc,
        "Unlevered FCF": ufcf,
        "Discount period": periods,
        "Discount factor": discount,
        "PV of FCF": pv_ufcf,
    }
    cols = [f"Year {i}" for i in range(1, a.years + 1)]
    return pd.DataFrame(rows, index=cols).T


def terminal_fcf(proj: pd.DataFrame, a: Assumptions) -> float:
    """Free cash flow in year N+1, the numerator of the Gordon growth formula."""
    g = a.terminal_growth
    if a.gordon_basis == "last_fcf":
        return proj.loc["Unlevered FCF"].iloc[-1] * (1 + g)
    nopat_next = proj.loc["NOPAT"].iloc[-1] * (1 + g)
    if a.gordon_basis == "normalized":
        # Steady state: CapEx = D&A, working capital grows with revenue at g
        delta_nwc = proj.loc["Revenue"].iloc[-1] * g * a.nwc_pct
        return nopat_next - delta_nwc
    # Value driver (McKinsey): reinvestment needed to grow at g is g / RONIC of NOPAT
    return nopat_next * (1 - g / a.ronic) if a.ronic else np.nan


def exit_metric_value(proj: pd.DataFrame, a: Assumptions) -> float:
    row = {"EBITDA": "EBITDA", "EBIT": "EBIT", "Revenue": "Revenue"}[a.exit_metric]
    return proj.loc[row].iloc[-1]


def valuation(base_revenue: float, a: Assumptions, net_debt: float, shares: float) -> dict:
    """Run both terminal value methods and return EV, equity value and per-share value."""
    proj = project(base_revenue, a)
    sum_pv = proj.loc["PV of FCF"].sum()
    last_fcf = proj.loc["Unlevered FCF"].iloc[-1]
    last_ebitda = proj.loc["EBITDA"].iloc[-1]
    end_discount = 1 / (1 + a.wacc) ** a.years
    pg_discount = 1 / (1 + a.wacc) ** (a.years - 0.5 if a.tv_mid_year else a.years)

    out = {"projection": proj, "sum_pv_fcf": sum_pv}

    # Perpetuity growth (Gordon growth): TV = FCF(N+1) / (WACC - g)
    if a.wacc > a.terminal_growth:
        fcf_next = terminal_fcf(proj, a)
        tv = fcf_next / (a.wacc - a.terminal_growth)
        out["perpetuity"] = _bridge(sum_pv, tv, pg_discount, net_debt, shares)
        out["perpetuity"]["terminal_fcf"] = fcf_next
        out["perpetuity"]["implied_exit_multiple"] = tv / last_ebitda if last_ebitda else np.nan
    else:
        out["perpetuity"] = None  # undefined when WACC <= growth

    # Exit multiple: TV = metric(N) x multiple
    tv = exit_metric_value(proj, a) * a.exit_multiple
    out["exit"] = _bridge(sum_pv, tv, end_discount, net_debt, shares)
    out["exit"]["implied_ebitda_multiple"] = tv / last_ebitda if last_ebitda else np.nan
    out["exit"]["implied_perpetuity_growth"] = (
        (tv * a.wacc - last_fcf) / (tv + last_fcf) if (tv + last_fcf) else np.nan
    )
    return out


def _bridge(sum_pv, tv, tv_discount, net_debt, shares):
    pv_tv = tv * tv_discount
    ev = sum_pv + pv_tv
    equity = ev - net_debt
    return {
        "terminal_value": tv,
        "pv_terminal_value": pv_tv,
        "enterprise_value": ev,
        "tv_pct_of_ev": pv_tv / ev if ev else np.nan,
        "equity_value": equity,
        "per_share": equity / shares if shares else np.nan,
    }


def sensitivity(base_revenue, a, net_debt, shares, waccs, others, method):
    """Per-share value grid. Rows = WACC, columns = terminal growth or exit multiple."""
    grid = []
    for w in waccs:
        row = []
        for o in others:
            if method == "perpetuity":
                aa = replace(a, wacc=w, terminal_growth=o)
                res = valuation(base_revenue, aa, net_debt, shares)["perpetuity"]
                row.append(res["per_share"] if res else np.nan)
            else:
                aa = replace(a, wacc=w, exit_multiple=o)
                row.append(valuation(base_revenue, aa, net_debt, shares)["exit"]["per_share"])
        grid.append(row)
    return pd.DataFrame(grid, index=waccs, columns=others)


def steps(center: float, width: float, step: float) -> list:
    """e.g. steps(0.09, 0.01, 0.005) -> [0.08, 0.085, 0.09, 0.095, 0.10]"""
    n = int(round(width / step)) if step else 0
    return [round(center + i * step, 6) for i in range(-n, n + 1)]


def implied_terminal_growth(base_revenue, a, net_debt, shares, price):
    """Perpetuity growth rate that makes the perpetuity-method value equal today's price."""
    lo, hi = -0.05, a.wacc - 0.0005

    def f(g):
        res = valuation(base_revenue, replace(a, terminal_growth=g), net_debt, shares)["perpetuity"]
        return res["per_share"] - price

    if not price or f(lo) > 0 or f(hi) < 0:
        return None  # price is outside what any sensible growth rate can produce
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def implied_exit_multiple(base_revenue, a, net_debt, shares, price):
    """Exit multiple (on the chosen metric) that makes the exit-method value equal today's price."""
    if not price:
        return None
    proj = project(base_revenue, a)
    metric = exit_metric_value(proj, a)
    if metric <= 0:
        return None
    needed_pv_tv = price * shares + net_debt - proj.loc["PV of FCF"].sum()
    return needed_pv_tv * (1 + a.wacc) ** a.years / metric


def implied_wacc(base_revenue, a, net_debt, shares, price):
    """WACC that makes the perpetuity-method value equal today's price (value falls as WACC rises)."""
    if not price:
        return None
    lo, hi = a.terminal_growth + 0.001, 0.40

    def f(w):
        res = valuation(base_revenue, replace(a, wacc=w), net_debt, shares)["perpetuity"]
        return res["per_share"] - price

    if f(lo) < 0 or f(hi) > 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2
