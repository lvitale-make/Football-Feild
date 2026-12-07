# Football-Feild

DCF, Comps & Precedents Valuation tool

Type in a ticker and the tool pulls the company's financials straight from SEC EDGAR (10-K / 10-Q). Set your value drivers, and it builds the DCF and plots the valuation range on a football field chart.

## What's built (DCF)

- **Auto data pull:** revenue, EBIT, D&A, CapEx, taxes, interest, cash and marketable securities, debt and shares from SEC EDGAR; price and 52-week range from Yahoo Finance
- **Six key inputs:** revenue growth, EBIT margin, WACC, terminal growth, exit multiple and projection years (3–15). Everything else is pre-filled and sits in tabs below. A reset button puts every input back to its default
- **Sourced WACC:** 10-yr Treasury from FRED, implied equity risk premium from Damodaran (NYU Stern), beta from a 5-yr monthly regression against the S&P 500 (Blume-adjusted), cost of debt, tax rate and debt from EDGAR. Every input is editable, with a full cost of equity and WACC build
- **Terminal value:** Gordon growth on final-year FCF, and an exit EV/EBITDA multiple from peers at the 25th, median or 75th percentile. Peers are pulled from the same industry and sector, within 10x of the company's size, with multiples calculated from their EDGAR filings
- **Football field:** exit-multiple bar spans the peer 25th–75th percentile with the median marked; perpetuity bar spans the WACC and growth sensitivity with the base case marked; plus the 52-week range and current price
- **Reality check:** the WACC, perpetuity growth and exit multiple that today's share price implies

## Comparable companies

- Peers pre-selected from the same industry and sector, within 10x of the company's market cap; tick or untick any of them, or add tickers
- EV/EBITDA, EV/Revenue and P/E from each company's latest 10-K and today's price, with 25th / median / mean / 75th
- Pick the multiple, the percentile and an optional premium or discount to peers

## Precedent transactions

- Default: comps EV/EBITDA plus a control premium (30% default, the median US control premium in academic studies), adjustable
- Or enter your own deals (target, acquirer, year, EV, EBITDA) and use their multiples at the 25th / median / 75th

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
