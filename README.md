# Football-Feild

DCF, Comps & Precedents Valuation tool

Type in a ticker and the tool pulls the company's financials straight from SEC EDGAR (10-K / 10-Q). Set your value drivers, and it builds the DCF and plots the valuation range on a football field chart.

## What's built (v1 — DCF)

- **Auto data pull:** revenue, EBIT, D&A, CapEx, taxes, interest, cash and marketable securities, debt and shares from SEC EDGAR (free, no API key); price, 52-week range and beta from Yahoo Finance
- **Five key inputs:** revenue growth, EBIT margin, WACC, terminal growth and exit multiple. Everything else is pre-filled from filings and sits in tabs below
- **Editable formulas (WACC and Terminal value sub-tabs under DCF model):** WACC build (risk-free, beta, ERP, premium, cost of debt, weights, or type cost of equity directly) and terminal value (Gordon FCF basis: last-year, normalized or value-driver; mid-year TV discount; exit metric EBITDA / EBIT / Revenue)
- **Defaults grounded in real data:** analyst consensus revenue growth (falls back to historical CAGR), last fiscal year's EBIT margin, live 10-yr Treasury yield and beta for CAPM, and an exit multiple equal to the median EV/EBITDA of industry peers, calculated from their EDGAR financials
- **Reality check:** shows the WACC, perpetuity growth rate and exit multiple that today's share price implies
- **Model:** 3–10 year unlevered FCF build, mid-year convention, perpetuity growth and exit multiple terminal values, EV → equity bridge
- **Range:** WACC × growth and WACC × exit multiple sensitivity tables
- **Football field:** low–high implied share price for each DCF method, with the base case, current price and 52-week range

Coming next: comparable companies, then precedent transactions.

## Files

- `app.py` — the Streamlit interface
- `dcf.py` — DCF math
- `edgar.py` — SEC EDGAR and market data pull

## Run it

Live on Streamlit Community Cloud: connect this repo at [share.streamlit.io](https://share.streamlit.io), main file `app.py`.

Add this under **Settings → Secrets** so the SEC accepts the requests (they ask for a name and email):

```toml
SEC_USER_AGENT = "Your Name your-email@example.com"
```

Locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```
