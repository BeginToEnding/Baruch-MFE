# Data Description

This project uses three raw files, stored in `data/`. All facts below were checked directly against the files.

| File | Rows | Coverage | Frequency |
|---|---|---|---|
| `sp500_prices_with_metadata.parquet` | 2,532,720 | 504 tickers, 1997-12-31 to 2020-11-24 | Daily (trading days) |
| `sp500_metadata.csv` | 504 | One row per ticker | Static snapshot |
| `FamaFrench_5_Factors_daily_returns.csv` | 14,852 | 1963-07-01 to 2022-06-30 | Daily |

---

## 1. `sp500_prices_with_metadata.parquet`: daily stock panel (long format)

| Column | Type | Meaning |
|---|---|---|
| `date` | datetime | Trading date. |
| `ticker` | str | Ticker symbol (e.g. `AAPL`, `BRK.B`). |
| `name` | str | Company name. |
| `sector` | str | Sector label (11 sectors; Yahoo-style names such as *Technology*, *Financial Services*). Constant over time for each ticker. |
| `industry` | str | Finer industry label (114 distinct values). Constant over time for each ticker. |
| `market_cap_scale` | str | Size bucket (`4 - Mid`, `5 - Large`, `6 - Mega`). **Static snapshot**: one value per ticker for all dates. 0.42% missing. |
| `open`, `high`, `low` | float | Daily open, high and low prices, **split-adjusted** (same adjustment basis as `adj_close`). |
| `adj_close` | float | Closing price **adjusted for splits only, not for dividends**. Example: AAPL `close_unadj / adj_close` is constant at 28 (7:1 split × 4:1 split) across ex-dividend dates, and KO's ratio stays at 1 across its 2019-11-29 ex-date. |
| `close_unadj` | float | Raw, unadjusted closing price as printed on the day. |
| `volume` | float | Daily share volume, **split-adjusted** (AAPL shows about 300M shares/day in early June 2014, before its 7:1 split). 0.01% of rows are zero. |
| `dividends` | float | Cash dividend per share on the ex-date, in **split-adjusted** units (AAPL 2012-08-09: 0.095 = $2.65 / 28). 0 on non-ex-dates. |

**Implications for the project**
- **Returns**: `adj_close` returns are *price* returns. The Fama–French factors are total-return based, so the project uses total returns:
  r_t = (adj_close_t + dividends_t) / adj_close_{t-1} − 1.
- **Dollar volume**: `adj_close × volume` is the correct dollar volume, because both are split-adjusted. `close_unadj × volume` would overstate pre-split dollar volume by the cumulative split factor.
- **No intraday or fundamental data**: no shares outstanding, market cap, turnover, VWAP, minute bars or financial statements. Turnover-based factors use relative volume (volume ÷ trailing 252-day mean volume). VWAP-based factors use the typical price (H+L+C)/3.

## 2. `sp500_metadata.csv`: static company attributes

| Column | Meaning | Usage |
|---|---|---|
| `ticker` | Ticker symbol (join key) | Key |
| `name` | Company name | Not used |
| `exchange` | Listing exchange (NYSE 367, NASDAQ 136, BATS 1) | Static binary feature (snapshot; slight look-ahead noted) |
| `sector` | Sector (same as in the price file) | Sector cap constraint, relational attention bias, industry features |
| `industry` | Industry (114 values) | Relational attention bias, industry-peer features |
| `scalemarketcap` | Size bucket snapshot | **Not used**: a present-day snapshot would leak future information |
| `scalerevenue` | Revenue bucket snapshot | **Not used**: same reason |
| `location` | Headquarters, e.g. `California; U.S.A` (43 values) | Geographic-peer relation (same state, different sector) |

## 3. `FamaFrench_5_Factors_daily_returns.csv`: factor returns

| Column | Meaning |
|---|---|
| `Date` | YYYYMMDD integer |
| `Mkt-RF` | Market excess return |
| `SMB` | Small minus big (size) |
| `HML` | High minus low book-to-market (value) |
| `RMW` | Robust minus weak profitability |
| `CMA` | Conservative minus aggressive investment |
| `RF` | Risk-free rate (1-month T-bill) |

All values are in **percent per day** (divide by 100). Weekly factor returns are compounded daily returns: ∏(1+f_d) − 1.

---

## 4. How the data are used in this project

| Item | Choice |
|---|---|
| Sample window | 2000-01-01 to 2020-11-24 for modelling. Daily data from 1998 are used only to warm up long rolling windows. |
| Trading calendar | Dates present in the FF5 file (5,259 trading days in 2000–2020). |
| Strategy frequency | Weekly, Friday close (`W-FRI`), about 1,090 weeks. |
| Universe | **Point-in-time top 100**: each week, the 100 largest stocks by trailing 52-week mean dollar volume (`adj_close × volume`), among stocks with at least 52 weeks of history. `GOOG` is dropped as a duplicate share class of `GOOGL`. |
| Target | Next-week FF5 residual return, r_{t+1} − RF_{t+1} − β̂_t′ f_{t+1}, with β̂_t estimated only on data up to t. |
| Out-of-sample backtest | 2006-01 to 2020-11, with the 2018-11 to 2020-11 sub-window reported separately. 2001–2005 is the burn-in period used for feature selection. |

## 5. Known limitations

- **Survivorship bias**: the 504 tickers are (approximately) a recent S&P 500 constituent list. Firms that left the index before then are absent, which inflates historical returns of any long-only strategy. A point-in-time liquidity ranking reduces, but cannot remove, this bias.
- **Static classifications**: sector, industry, location and exchange are present-day snapshots applied to all history.
- **Late listings**: 130 tickers start after January 2000 (e.g. GOOGL, V, MA, FB). They enter the universe only after 52 weeks of history.
- **Partial final week**: prices end on Tuesday 2020-11-24, so the last weekly bar is incomplete.
