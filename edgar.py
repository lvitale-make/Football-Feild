"""Pulls company financials from SEC EDGAR (free, no API key) and the share price from Yahoo Finance.

The SEC asks every request to carry a User-Agent with a name and an email.
Set SEC_USER_AGENT in Streamlit secrets (or as an environment variable), e.g.
    SEC_USER_AGENT = "Lucas Vitale your-email@tulane.edu"
"""

import os
from datetime import date

import requests

DEFAULT_UA = "Football-Feild valuation tool (github.com/lvitale-make/football-feild)"

# XBRL tags in priority order. Companies use different tags, and some switch tags over the years.
REVENUE = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]
EBIT = ["OperatingIncomeLoss"]
DA = [
    "DepreciationDepletionAndAmortization",
    "DepreciationAmortizationAndAccretionNet",
    "DepreciationAndAmortization",
    "Depreciation",
]
CAPEX = ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]
TAX = ["IncomeTaxExpenseBenefit"]
PRETAX = [
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
]
INTEREST = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"]
CASH = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]
DEBT_TOTAL = ["LongTermDebt"]
DEBT_NONCURRENT = ["LongTermDebtNoncurrent"]
DEBT_CURRENT = ["LongTermDebtCurrent", "DebtCurrent"]
SHORT_TERM = ["ShortTermBorrowings", "CommercialPaper"]


def _user_agent():
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        try:
            import streamlit as st
            ua = st.secrets.get("SEC_USER_AGENT")
        except Exception:
            ua = None
    return ua or DEFAULT_UA


def _get(url):
    r = requests.get(url, headers={"User-Agent": _user_agent()}, timeout=20)
    r.raise_for_status()
    return r.json()


def ticker_map() -> dict:
    """{'AAPL': {'cik': 320193, 'name': 'Apple Inc.'}, ...}"""
    raw = _get("https://www.sec.gov/files/company_tickers.json")
    return {v["ticker"].upper(): {"cik": int(v["cik_str"]), "name": v["title"]} for v in raw.values()}


def company_facts(cik: int) -> dict:
    return _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")


def _entries(facts, tag, unit="USD", taxonomy="us-gaap"):
    try:
        return facts["facts"][taxonomy][tag]["units"][unit]
    except KeyError:
        return []


def _days(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def annual(facts, tags, unit="USD") -> dict:
    """Full-year values from 10-K filings: {fiscal_year_end_date: value}.

    For each year, the first tag in the list that has a value wins. Later filings
    (restatements) overwrite earlier ones for the same period.
    """
    out = {}
    for tag in reversed(tags):  # reversed so higher-priority tags overwrite
        per_tag = {}
        for e in _entries(facts, tag, unit):
            if not e.get("form", "").startswith("10-K") or "start" not in e:
                continue
            if not 330 <= _days(e["start"], e["end"]) <= 400:
                continue  # skip quarters and odd stub periods
            prev = per_tag.get(e["end"])
            if prev is None or e["filed"] >= prev["filed"]:
                per_tag[e["end"]] = e
        out.update({end: e["val"] for end, e in per_tag.items()})
    return dict(sorted(out.items()))


def latest_instant(facts, tags, unit="USD", taxonomy="us-gaap"):
    """Most recent balance-sheet value (from a 10-K or 10-Q). Returns (value, as_of) or (None, None)."""
    for tag in tags:
        pts = [e for e in _entries(facts, tag, unit, taxonomy) if "start" not in e
               and e.get("form", "")[:4] in ("10-K", "10-Q")]
        if pts:
            e = max(pts, key=lambda x: (x["end"], x["filed"]))
            return e["val"], e["end"]
    return None, None


def total_debt(facts):
    """Best-effort total debt from the latest balance sheet."""
    total, as_of = latest_instant(facts, DEBT_TOTAL)
    if total is None:
        nc, as_of = latest_instant(facts, DEBT_NONCURRENT)
        cur, _ = latest_instant(facts, DEBT_CURRENT)
        if nc is None and cur is None:
            return 0.0, None
        total = (nc or 0) + (cur or 0)
    st_debt, _ = latest_instant(facts, SHORT_TERM)
    return float(total) + float(st_debt or 0), as_of


def load_company(ticker: str) -> dict:
    """Everything the DCF needs, in $ millions (shares in millions)."""
    ticker = ticker.upper().strip()
    tmap = ticker_map()
    if ticker not in tmap:
        raise ValueError(f"{ticker} isn't in the SEC's ticker list. It has to be a US-listed company.")
    cik, name = tmap[ticker]["cik"], tmap[ticker]["name"]
    facts = company_facts(cik)

    rev = annual(facts, REVENUE)
    ebit = annual(facts, EBIT)
    da = annual(facts, DA)
    capex = annual(facts, CAPEX)
    tax = annual(facts, TAX)
    pretax = annual(facts, PRETAX)
    interest = annual(facts, INTEREST)

    years = sorted(rev)[-5:]
    hist = []
    for y in years:
        r = rev.get(y)
        hist.append({
            "fiscal_year_end": y,
            "revenue": _mm(r),
            "ebit": _mm(ebit.get(y)),
            "da": _mm(da.get(y)),
            "capex": _mm(capex.get(y)),
            "tax": _mm(tax.get(y)),
            "pretax": _mm(pretax.get(y)),
            "interest": _mm(interest.get(y)),
        })

    cash, cash_date = latest_instant(facts, CASH)
    debt, _ = total_debt(facts)
    shares, _ = latest_instant(facts, ["EntityCommonStockSharesOutstanding"], unit="shares", taxonomy="dei")
    if shares is None:
        diluted = annual(facts, ["WeightedAverageNumberOfDilutedSharesOutstanding"], unit="shares")
        shares = list(diluted.values())[-1] if diluted else None

    return {
        "ticker": ticker,
        "name": name,
        "cik": cik,
        "history": hist,
        "cash": _mm(cash) or 0.0,
        "debt": _mm(debt) or 0.0,
        "balance_sheet_date": cash_date,
        "shares": _mm(shares),
    }


def _mm(x):
    return None if x is None else float(x) / 1e6


def market_data(ticker: str) -> dict:
    """Price, 52-week range and beta from Yahoo Finance. Returns {} if it fails."""
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        info = t.info or {}
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if price is None:
            h = t.history(period="5d")
            price = float(h["Close"].iloc[-1]) if len(h) else None
        return {
            "price": price,
            "low_52w": info.get("fiftyTwoWeekLow"),
            "high_52w": info.get("fiftyTwoWeekHigh"),
            "beta": info.get("beta"),
        }
    except Exception:
        return {}
