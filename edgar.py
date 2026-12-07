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
NET_INCOME = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
INTEREST = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"]
CASH = ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]
# Investments that count as cash for the EV bridge (Apple, Alphabet etc. hold most of their cash here)
INVESTMENTS_CURRENT = ["MarketableSecuritiesCurrent", "ShortTermInvestments",
                       "AvailableForSaleSecuritiesDebtSecuritiesCurrent"]
INVESTMENTS_NONCURRENT = ["MarketableSecuritiesNoncurrent", "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
                          "LongTermInvestments"]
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


def _same_date(facts, tags, as_of):
    """Balance-sheet value for the same date as the cash figure, so the bridge isn't mixing periods."""
    if not as_of:
        return None
    for tag in tags:
        pts = [e for e in _entries(facts, tag) if "start" not in e and e["end"] == as_of]
        if pts:
            return max(pts, key=lambda x: x["filed"])["val"]
    return None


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
    net_income = annual(facts, NET_INCOME)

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
            "net_income": _mm(net_income.get(y)),
        })

    cash, cash_date = latest_instant(facts, CASH)
    inv_c = _same_date(facts, INVESTMENTS_CURRENT, cash_date)
    inv_nc = _same_date(facts, INVESTMENTS_NONCURRENT, cash_date)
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
        "investments": (_mm(inv_c) or 0.0) + (_mm(inv_nc) or 0.0),
        "debt": _mm(debt) or 0.0,
        "balance_sheet_date": cash_date,
        "shares": _mm(shares),
    }


def _mm(x):
    return None if x is None else float(x) / 1e6


def market_data(ticker: str) -> dict:
    """Price, 52-week range, beta, industry and analyst revenue growth from Yahoo Finance.
    Every field is optional: returns whatever it could get."""
    out = {}
    try:
        import yfinance as yf
        import time
        t = yf.Ticker(ticker)
        info = {}
        for attempt in range(3):  # Yahoo throttles shared cloud servers; retry before giving up
            try:
                info = t.info or {}
            except Exception:
                info = {}
            if info.get("industryKey") or info.get("currentPrice"):
                break
            time.sleep(1.5 * (attempt + 1))
        h = t.history(period="1y")  # separate endpoint: price and 52-week range if info failed
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if price is None and len(h):
            price = float(h["Close"].iloc[-1])
        out.update({
            "price": price,
            "low_52w": info.get("fiftyTwoWeekLow") or (float(h["Low"].min()) if len(h) else None),
            "high_52w": info.get("fiftyTwoWeekHigh") or (float(h["High"].max()) if len(h) else None),
            "beta": info.get("beta"),
            "industry_key": info.get("industryKey"),
            "industry": info.get("industry"),
            "sector_key": info.get("sectorKey"),
            "sector": info.get("sector"),
        })
        try:
            est = t.revenue_estimate  # rows: 0q, +1q, 0y, +1y; 'growth' column is decimal
            if est is not None and "growth" in est.columns:
                for row, key in (("0y", "growth_y1"), ("+1y", "growth_y2")):
                    if row in est.index and est.loc[row, "growth"] == est.loc[row, "growth"]:
                        out[key] = float(est.loc[row, "growth"])
        except Exception:
            pass
    except Exception:
        pass
    return out


DAMODARAN_FALLBACK = (0.0462, "Dec 1, 2026")  # last known value, used only if the live page can't be read


def risk_free_rate():
    """10-yr US Treasury yield. Source: FRED (St. Louis Fed, series DGS10), falling back to Yahoo ^TNX.
    Returns (rate, source, as_of) or (None, None, None)."""
    try:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10", timeout=15)
        r.raise_for_status()
        rows = [ln.split(",") for ln in r.text.strip().splitlines()[1:]]
        rows = [(d, v) for d, v in rows if v not in ("", ".")]
        d, v = rows[-1]
        return float(v) / 100, "FRED (10-yr Treasury, DGS10)", d
    except Exception:
        pass
    try:
        import yfinance as yf
        h = yf.Ticker("^TNX").history(period="5d")
        if len(h):
            return float(h["Close"].iloc[-1]) / 100, "Yahoo Finance (^TNX)", str(h.index[-1].date())
    except Exception:
        pass
    return None, None, None


def damodaran_erp():
    """Implied equity risk premium published monthly by Prof. Aswath Damodaran (NYU Stern).
    Returns (erp, as_of, live) where live is False if the fallback value was used."""
    import re
    try:
        r = requests.get("https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm", timeout=15,
                         headers={"User-Agent": _user_agent()})
        r.raise_for_status()
        text = re.sub(r"<[^>]+>", " ", r.text)
        text = re.sub(r"\s+", " ", text)
        m = re.search(r"Implied ERP on ([A-Za-z]+ \d{1,2}, \d{4}) = ([\d.]+)%", text)
        if m:
            return float(m.group(2)) / 100, m.group(1), True
    except Exception:
        pass
    return DAMODARAN_FALLBACK[0], DAMODARAN_FALLBACK[1], False


def regression_beta(ticker: str):
    """5-yr monthly regression of the stock's returns on the S&P 500. Returns
    {'raw', 'adjusted' (Blume: 0.67 raw + 0.33), 'months'} or {}."""
    try:
        import yfinance as yf
        px = yf.download([ticker, "^GSPC"], period="5y", interval="1mo", auto_adjust=True,
                         progress=False)["Close"].dropna()
        rets = px.pct_change().dropna()
        if len(rets) < 24:
            return {}
        cov = rets[ticker].cov(rets["^GSPC"])
        raw = cov / rets["^GSPC"].var()
        return {"raw": float(raw), "adjusted": float(0.67 * raw + 0.33), "months": int(len(rets))}
    except Exception:
        return {}


def find_peers(ticker: str, industry_key, sector_key, n=16) -> list:
    """Candidate peers: the largest US-listed companies in the same Yahoo industry, plus the
    largest in the same sector. The app then keeps the ones closest in size to the target.
    Only tickers the SEC knows, so EDGAR has their financials."""
    import yfinance as yf
    sec = ticker_map()
    picks = []

    def add_from(df, limit):
        if df is None or len(df) == 0:
            return
        added = 0
        for sym in df.index:
            s = str(sym).upper()
            if s != ticker.upper() and s in sec and s not in picks and "." not in s:
                picks.append(s)
                added += 1
            if added >= limit:
                break

    for key, cls in ((industry_key, getattr(yf, "Industry", None)), (sector_key, getattr(yf, "Sector", None))):
        if key and cls:
            try:
                add_from(cls(key).top_companies, n // 2)
            except Exception:
                pass
    return picks[:n]


def peer_multiple(ticker: str) -> dict:
    """EV / EBITDA and EV / Revenue for one company: financials from EDGAR, price from Yahoo."""
    co = load_company(ticker)
    h = [r for r in co["history"] if r["revenue"]]
    if not h:
        raise ValueError("no revenue in EDGAR")
    last = h[-1]
    ebitda = (last["ebit"] or 0) + (last["da"] or 0) if last["ebit"] is not None else None
    px = market_data(ticker).get("price")
    if not px or not co["shares"]:
        raise ValueError("no price or share count")
    mcap = px * co["shares"]
    ev = mcap + co["debt"] - co["cash"] - co["investments"]
    return {
        "Ticker": ticker,
        "Company": co["name"],
        "Market cap ($mm)": mcap,
        "EV ($mm)": ev,
        "Revenue ($mm)": last["revenue"],
        "EBITDA ($mm)": ebitda,
        "Net income ($mm)": last.get("net_income"),
        "EV / Revenue": ev / last["revenue"] if last["revenue"] else None,
        "P / E": mcap / last["net_income"] if last.get("net_income") and last["net_income"] > 0 else None,
        "EV / EBITDA": ev / ebitda if ebitda and ebitda > 0 else None,
        "Fiscal year": last["fiscal_year_end"],
    }
