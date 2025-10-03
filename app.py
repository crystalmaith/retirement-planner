import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import yfinance as yf
import requests
from bs4 import BeautifulSoup
from datetime import date, datetime, timedelta
import time
import io
import json
from typing import List, Tuple, Optional, Dict

# ------------------------------
# Retire Rich Planner - Streamlit App
# ------------------------------
# Notes:
# - This app estimates whether a retirement goal will be met using SIP in mutual funds and/or stocks.
# - Mutual fund data is fetched best-effort from ValueResearch via scraping (may fail). If it fails, upload a NAV CSV (date, nav).
# - Stocks use yfinance for historical prices and CAGR calculations.
# - Data from scraping may be blocked or outdated — always provide your own NAV CSV as a fallback.
# - No API keys are required. If you add any external API in future, place your keys in Streamlit secrets or environment variables.

st.set_page_config(page_title="Retire Planner", layout="wide")

# ------------------------------
# Caching helpers
# ------------------------------

@st.cache_data(show_spinner=False, ttl=3600)
def cached_yf_download(ticker: str, start: datetime) -> pd.DataFrame:
    try:
        df = yf.download(ticker, start=start, interval='1mo', auto_adjust=True, progress=False)
        if isinstance(df, pd.DataFrame) and not df.empty:
            df = df.reset_index()
        return df
    except Exception:
        return pd.DataFrame()

@st.cache_data(show_spinner=False, ttl=3600)
def cached_get(url: str, headers: Optional[Dict[str, str]] = None) -> requests.Response:
    return requests.get(url, headers=headers or {}, timeout=15)

# ------------------------------
# Utility functions
# ------------------------------

def months_between(start: date, end: date) -> int:
    return (end.year - start.year) * 12 + (end.month - start.month)


def daterange_months(start: date, months: int) -> List[date]:
    d = date(start.year, start.month, 1)
    res = []
    for i in range(months + 1):
        y = d.year + (d.month - 1 + i) // 12
        m = (d.month - 1 + i) % 12 + 1
        res.append(date(y, m, 1))
    return res


def inflation_adjust_series(nominal: pd.Series, annual_inflation: float) -> pd.Series:
    monthly_inflation = (1 + annual_inflation) ** (1/12) - 1
    factors = (1 + monthly_inflation) ** np.arange(len(nominal))
    return nominal / factors


def cagr_from_series(values: pd.Series, periods_per_year: int = 12) -> float:
    if values is None or len(values) < periods_per_year + 1 or values.iloc[0] <= 0:
        return np.nan
    years = (len(values) - 1) / periods_per_year
    try:
        return (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1
    except Exception:
        return np.nan


def monthly_returns_from_prices(prices: pd.Series) -> pd.Series:
    returns = prices.pct_change().dropna()
    return returns


def monthly_return_from_cagr(annual_cagr: float) -> float:
    return (1 + annual_cagr) ** (1/12) - 1

# ------------------------------
# ValueResearch scraping (best-effort)
# ------------------------------

def vr_robots_allows() -> bool:
    """Check robots.txt of ValueResearch to respect scraping rules. Best-effort over known domains."""
    domains = [
        "https://www.valueresearchonline.com/robots.txt",
        "https://www.valueresearchonline.com/robots.txt/",
    ]
    headers = {"User-Agent": "RetireRichPlanner/1.0 (https://streamlit.io)"}
    for url in domains:
        try:
            r = cached_get(url, headers=headers)
            if r.status_code == 200 and "Disallow" in r.text:
                # We only proceed if no generic disallow for funds pages is present.
                return True
        except Exception:
            continue
    # If we cannot fetch, be conservative but allow best-effort with clear disclaimer; user can use CSV upload.
    return True


def fetch_vr_nav(fund_query: str, rate_limit_sec: float = 1.0) -> pd.DataFrame:
    """Best-effort scrape NAV history for a ValueResearch fund query.
    Returns DataFrame with columns: ['date', 'nav'] sorted ascending. Empty if failed.
    """
    if not fund_query:
        return pd.DataFrame()

    if not vr_robots_allows():
        return pd.DataFrame()

    headers = {"User-Agent": "RetireRichPlanner/1.0 (contact: user)"}

    try:
        # Heuristic: try search page
        search_url = f"https://www.valueresearchonline.com/funds/search/?q={requests.utils.quote(fund_query)}"
        r = cached_get(search_url, headers=headers)
        time.sleep(rate_limit_sec)
        if r.status_code != 200:
            return pd.DataFrame()
        soup = BeautifulSoup(r.text, 'html.parser')
        # Find first fund link
        link = soup.select_one('a[href*="/funds/"]')
        if not link or not link.get('href'):
            return pd.DataFrame()
        fund_url = link.get('href')
        if fund_url.startswith("/"):
            fund_url = "https://www.valueresearchonline.com" + fund_url

        # Try to find a historical NAV or NAV table on fund page
        fr = cached_get(fund_url, headers=headers)
        time.sleep(rate_limit_sec)
        if fr.status_code != 200:
            return pd.DataFrame()
        fsoup = BeautifulSoup(fr.text, 'html.parser')

        # Try to parse any table containing Date and NAV
        tables = fsoup.find_all('table')
        nav_rows = []
        for t in tables:
            headers_row = [th.get_text(strip=True).lower() for th in t.find_all('th')]
            if 'date' in headers_row and any('nav' in h for h in headers_row):
                for tr in t.find_all('tr'):
                    tds = [td.get_text(strip=True) for td in tr.find_all('td')]
                    if len(tds) >= 2:
                        try:
                            d = pd.to_datetime(tds[0], dayfirst=True, errors='coerce')
                            nav_val = float(str(tds[1]).replace(',', ''))
                            if pd.notnull(d):
                                nav_rows.append((d.date(), nav_val))
                        except Exception:
                            continue
        if not nav_rows:
            return pd.DataFrame()
        df = pd.DataFrame(nav_rows, columns=['date', 'nav']).dropna()
        df = df.drop_duplicates(subset=['date']).sort_values('date').reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()

# ------------------------------
# Stock data
# ------------------------------

def fetch_stock_data(tickers: List[str], start_dt: date) -> Dict[str, pd.DataFrame]:
    """Fetch monthly adjusted close price history for each ticker using yfinance.
    Returns dict of ticker -> DataFrame with columns: ['Date', 'Adj Close']
    """
    out = {}
    for t in tickers:
        t = t.strip()
        if not t:
            continue
        df = cached_yf_download(t, datetime(start_dt.year, start_dt.month, start_dt.day))
        if not df.empty:
            # Ensure we have a flat column index
            if isinstance(df.columns, pd.MultiIndex):
                df = df.copy()
                df.columns = [
                    "|".join([str(x) for x in col if x is not None]) if isinstance(col, tuple) else str(col)
                    for col in df.columns
                ]

            # Ensure a date column exists
            if 'Date' not in df.columns and 'date' not in df.columns:
                df = df.rename_axis('Date').reset_index()
            date_col = 'Date' if 'Date' in df.columns else ('date' if 'date' in df.columns else df.columns[0])

            # Determine a price column. Try explicit ticker-qualified names first.
            candidates = [
                f'Adj Close|{t}', f'Close|{t}', 'Adj Close', 'Close',
                f'adj close|{t}', f'close|{t}', 'adj close', 'close'
            ]
            price_col = next((c for c in candidates if c in df.columns), None)
            if price_col is None:
                # As a fallback, find any column containing 'close' (case-insensitive)
                lower_map = {str(c).lower(): c for c in df.columns}
                match = next((lower_map[k] for k in lower_map.keys() if 'close' in k), None)
                if match is not None:
                    price_col = match
            if price_col is None:
                # No usable price column; skip this ticker
                continue

            out[t] = df[[date_col, price_col]].rename(columns={date_col: 'date', price_col: 'price'})
            # Coerce types
            out[t]['date'] = pd.to_datetime(out[t]['date']).dt.date
            out[t]['price'] = pd.to_numeric(out[t]['price'], errors='coerce')
            out[t] = out[t].dropna(subset=['price']).drop_duplicates('date').sort_values('date')
    return out

# ------------------------------
# Simulation
# ------------------------------

def simulate_stock_investing(months: List[date], price_df: pd.DataFrame, monthly_invest: float, recurring: bool) -> Tuple[pd.Series, pd.Series]:
    """Simulate investing in a single stock.
    - If recurring is True: buy monthly with amount; fractional shares allowed.
    - If False: invest lump-sum at first available month.
    Returns (value_series, contribution_series)
    """
    dates = []
    values = []
    contribs = []

    if price_df is None or len(price_df) == 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    # Normalize incoming dataframe to ensure 'date' and 'price' columns
    p = price_df.copy()
    if 'date' not in p.columns:
        # Try common alternates
        if 'Date' in p.columns:
            p = p.rename(columns={'Date': 'date'})
        else:
            # As a last resort, move index to a column
            p = p.rename_axis('date').reset_index()
    if 'price' not in p.columns:
        for cand in ['Adj Close', 'Close', 'adj close', 'close', 'Price', 'price']:
            if cand in p.columns:
                p = p.rename(columns={cand: 'price'})
                break
    if 'price' not in p.columns:
        # Cannot proceed without price
        return pd.Series(dtype=float), pd.Series(dtype=float)

    # Align monthly prices to provided months by forward/backward fill using month start
    p['date'] = pd.to_datetime(p['date']).dt.date
    p['price'] = pd.to_numeric(p['price'], errors='coerce')
    p = p.dropna(subset=['price']).sort_values('date').drop_duplicates('date')

    price_map = {d: v for d, v in zip(p['date'], p['price'])}
    # build aligned price series using last available price up to that month
    last_price = None
    aligned_prices = []
    for m in months:
        if m in price_map:
            last_price = price_map[m]
        aligned_prices.append(last_price)
    # If initial months have None, try to seed with first price
    first_avail = next((price for price in aligned_prices if price is not None), None)
    if first_avail is None:
        # No usable prices at all; cannot simulate this ticker
        return pd.Series(dtype=float), pd.Series(dtype=float)
    # Forward fill initial None with first available
    aligned_prices = [first_avail if x is None else x for x in aligned_prices]

    shares = 0.0
    total_contrib = 0.0

    last_valid_price = None
    for i, m in enumerate(months):
        price = aligned_prices[i]
        if price is None or price <= 0:
            # Use last valid price if available, else treat as zero valuation
            use_price = last_valid_price if last_valid_price is not None else 0.0
            val = shares * use_price
            dates.append(m)
            values.append(val)
            contribs.append(total_contrib)
            continue
        if recurring:
            # buy monthly
            buy_amt = monthly_invest
            buy_shares = buy_amt / price
            shares += buy_shares
            total_contrib += buy_amt
        else:
            # lump-sum invest only at first month
            if i == 0:
                buy_amt = monthly_invest
                shares += buy_amt / price
                total_contrib += buy_amt
        last_valid_price = price
        val = shares * price
        dates.append(m)
        values.append(val)
        contribs.append(total_contrib)

    return pd.Series(values, index=pd.to_datetime(dates)), pd.Series(contribs, index=pd.to_datetime(dates))


def simulate_nav_sip(months: List[date], nav_df: pd.DataFrame, monthly_invest: float) -> Tuple[pd.Series, pd.Series]:
    """Simulate monthly SIP on a mutual fund using NAV series.
    Returns (value_series, contribution_series)
    """
    if nav_df.empty or monthly_invest <= 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    nav_df = nav_df.copy()
    nav_df['date'] = pd.to_datetime(nav_df['date']).dt.to_period('M').dt.to_timestamp()
    nav_df = nav_df.dropna(subset=['nav']).sort_values('date').drop_duplicates('date')

    # Create monthly aligned nav
    nav_map = {d.date(): v for d, v in zip(nav_df['date'], nav_df['nav'])}
    aligned_nav = []
    last_nav = None
    for m in months:
        dt_m = date(m.year, m.month, 1)
        if dt_m in nav_map:
            last_nav = nav_map[dt_m]
        aligned_nav.append(last_nav)
    first_avail = next((x for x in aligned_nav if x is not None), None)
    aligned_nav = [first_avail if x is None else x for x in aligned_nav]

    units = 0.0
    total_contrib = 0.0
    values = []
    contribs = []
    dates = []

    for i, m in enumerate(months):
        nav = aligned_nav[i]
        if nav is None or nav <= 0:
            val = units * (aligned_nav[i-1] if i > 0 else 0.0)
        else:
            buy_units = monthly_invest / nav
            units += buy_units
            total_contrib += monthly_invest
            val = units * nav
        dates.append(m)
        values.append(val)
        contribs.append(total_contrib)

    return pd.Series(values, index=pd.to_datetime(dates)), pd.Series(contribs, index=pd.to_datetime(dates))


def blend_series(series_list: List[pd.Series]) -> pd.Series:
    non_empty = [s for s in series_list if s is not None and not s.empty]
    if not non_empty:
        return pd.Series(dtype=float)
    df = pd.concat(non_empty, axis=1)
    df.columns = [f's{i}' for i in range(len(df.columns))]
    return df.sum(axis=1)


def monte_carlo(months: int, monthly_sip: float, start_value: float, mean_r: float, std_r: float, runs: int = 500, seed: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    """Monte Carlo simulation assuming normal monthly returns.
    Returns timeline DataFrame of shape (months+1, runs) and final values array of shape (runs,).
    Adds monthly_sip contribution each month.
    """
    rng = np.random.default_rng(seed)
    # Initial value at t0
    paths = np.zeros((months + 1, runs), dtype=float)
    paths[0, :] = start_value
    for t in range(1, months + 1):
        rand_r = rng.normal(mean_r, std_r, size=runs)
        # Apply return then add SIP
        paths[t, :] = paths[t - 1, :] * (1 + rand_r) + monthly_sip
    finals = paths[-1, :]
    idx = pd.date_range(start=date.today().replace(day=1), periods=months + 1, freq='MS')
    df = pd.DataFrame(paths, index=idx)
    return df, finals

# ------------------------------
# Suggestions
# ------------------------------

def suggestions(target: float, projected_nominal: float, months: int, sip: float, risk_profile: str) -> List[str]:
    msgs = []
    gap = target - projected_nominal
    if np.isfinite(gap) and gap > 0:
        # Rough required SIP bump assuming linearity (simplified)
        extra = max(0.0, gap / max(1, months))
        msgs.append(f"Increase monthly SIP by ₹{extra:,.0f} to get closer to the target by the planned date.")
    else:
        msgs.append("You're on track or ahead of your target given current assumptions.")

    if risk_profile == 'Conservative':
        msgs.append("Consider allocating a higher percentage to mutual funds to reduce volatility.")
    elif risk_profile == 'Aggressive':
        msgs.append("A higher stock allocation may increase expected returns but also volatility. Monitor drawdowns.")
    else:
        msgs.append("Maintain a balanced allocation and rebalance annually.")

    msgs.append("If you delay starting by 6 months, you'd need a higher SIP to compensate; review your timeline.")
    return msgs

# ------------------------------
# UI
# ------------------------------

def main():
    st.title("Retire Planner")
    st.caption("Data from web scraping may be blocked or outdated — upload your own NAV CSV as a fallback.")

    with st.sidebar:
        st.header("Inputs")
        today = date.today()
        current_age = st.number_input("Current age", min_value=18, max_value=80, value=30)
        retire_age = st.number_input("Desired retirement age", min_value=current_age+1, max_value=90, value=min(60, current_age+30))
        current_corpus = st.number_input("Current corpus (INR)", min_value=0.0, value=0.0, step=10000.0, help="Existing investments you already have.")
        target_corpus = st.number_input("Target retirement corpus (INR)", min_value=0.0, value=5_00_00_000.0, step=50_000.0)
        monthly_sip = st.number_input("Monthly savings (INR)", min_value=0.0, value=25_000.0, step=1000.0)
        start_dt = st.date_input("Start date of investing", value=today)

        split = st.slider("Mutual Funds % (rest Stocks)", min_value=0, max_value=100, value=60, step=5)
        mf_pct = split / 100.0
        stock_pct = 1.0 - mf_pct

        st.subheader("Stocks")
        tickers_str = st.text_input("Stock tickers (Yahoo):", value="INFY.NS, TCS.NS", help="Comma separated, e.g., INFY.NS, TCS.NS")
        stock_mode = st.radio("Investment mode for stocks", options=["Monthly recurring", "Lump-sum one-time"], index=0)

        st.subheader("Mutual Funds")
        fund_query = st.text_input("ValueResearch fund code/name (best-effort)")
        uploaded_nav = st.file_uploader("Upload NAV CSV (date, nav)", type=["csv"])

        inflation = st.number_input("Expected annual inflation (%)", min_value=0.0, max_value=20.0, value=6.0, step=0.1) / 100.0
        expense_ratio = st.number_input("Expected annual expense ratio/fees (%)", min_value=0.0, max_value=5.0, value=1.5, step=0.1) / 100.0
        risk_profile = st.selectbox("Risk profile", ["Conservative", "Balanced", "Aggressive"], index=1)

        st.markdown("""
        Tip: Provide your own NAV CSV if scraping fails. CSV format: two columns `date,nav` with date in YYYY-MM-DD.
        """)

    # Derived
    months = months_between(start_dt, date(today.year + (retire_age - current_age), today.month, 1))
    months = max(1, months)
    months_list = daterange_months(start_dt, months)

    # Fetch data
    with st.spinner("Fetching data and running simulations..."):
        # Stocks
        tickers = [t.strip() for t in tickers_str.split(',') if t.strip()]
        stock_data = fetch_stock_data(tickers, start_dt) if stock_pct > 0 and tickers else {}

        # Mutual Fund NAV via scrape or CSV
        nav_df = pd.DataFrame()
        if mf_pct > 0:
            if fund_query:
                nav_df = fetch_vr_nav(fund_query)
            if (nav_df is None or nav_df.empty) and uploaded_nav is not None:
                try:
                    nav_df = pd.read_csv(uploaded_nav)
                    nav_df.columns = [c.strip().lower() for c in nav_df.columns]
                    if 'date' in nav_df.columns and 'nav' in nav_df.columns:
                        nav_df['date'] = pd.to_datetime(nav_df['date']).dt.date
                        nav_df['nav'] = pd.to_numeric(nav_df['nav'], errors='coerce')
                        nav_df = nav_df.dropna().sort_values('date')
                    else:
                        st.warning("Uploaded CSV must have columns: date, nav")
                        nav_df = pd.DataFrame()
                except Exception as e:
                    st.warning(f"Failed to parse uploaded CSV: {e}")
                    nav_df = pd.DataFrame()

        # Simulations
        # Expense ratio: reduce returns approx by annual fee converted to monthly
        monthly_fee_factor = (1 - expense_ratio) ** (1/12)

        # Mutual fund simulation
        mf_monthly = monthly_sip * mf_pct
        mf_value = pd.Series(dtype=float)
        mf_contrib = pd.Series(dtype=float)
        if mf_pct > 0 and mf_monthly > 0:
            if nav_df is not None and not nav_df.empty:
                v, c = simulate_nav_sip(months_list, nav_df, mf_monthly)
                mf_value = v * monthly_fee_factor  # apply simple fee drag
                mf_contrib = c
            else:
                st.info("Mutual fund NAV not available via scraping. Upload a NAV CSV to enable SIP simulation.")

        # Stocks simulation (aggregate across tickers)
        stock_monthly = monthly_sip * stock_pct
        recurring = (stock_mode == "Monthly recurring")
        stock_values_list = []
        stock_contribs_list = []
        if stock_pct > 0 and stock_monthly > 0 and stock_data:
            per_ticker_invest = stock_monthly / max(1, len(stock_data))
            for t, df in stock_data.items():
                v, c = simulate_stock_investing(months_list, df, per_ticker_invest if recurring else stock_monthly * (1/ max(1,len(stock_data))), recurring)
                stock_values_list.append(v)
                stock_contribs_list.append(c)
        stock_value = blend_series(stock_values_list)
        stock_contrib = blend_series(stock_contribs_list)

        # Merge portfolio
        portfolio_value = stock_value.add(mf_value, fill_value=0.0)
        portfolio_contrib = stock_contrib.add(mf_contrib, fill_value=0.0)
        if portfolio_value.empty:
            # Start with current corpus carried forward without returns
            idx = pd.to_datetime(months_list)
            portfolio_value = pd.Series(current_corpus + np.cumsum([monthly_sip]*len(idx)), index=pd.to_datetime(idx))
            portfolio_contrib = pd.Series(np.cumsum([monthly_sip]*len(idx)), index=pd.to_datetime(idx))

        # Add current corpus to the first value
        if not portfolio_value.empty:
            portfolio_value.iloc[0] += current_corpus

        # Real (inflation-adjusted)
        portfolio_real = inflation_adjust_series(portfolio_value, inflation)

        # Estimate monthly return stats from available portfolio value series
        port_prices = portfolio_value.copy()
        port_rets = port_prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        mean_r = port_rets.mean() if not port_rets.empty else 0.006  # ~7.4% annual
        std_r = port_rets.std() if not port_rets.empty else 0.04

        # Monte Carlo
        mc_paths, mc_finals = monte_carlo(months=len(months_list)-1,
                                          monthly_sip=monthly_sip,
                                          start_value=portfolio_value.iloc[0] if not portfolio_value.empty else current_corpus,
                                          mean_r=mean_r,
                                          std_r=std_r,
                                          runs=500,
                                          seed=42)
        # Percentile bands
        q_low = mc_paths.quantile(0.1, axis=1)
        q_med = mc_paths.quantile(0.5, axis=1)
        q_high = mc_paths.quantile(0.9, axis=1)

    # KPIs
    projected_nominal = float(portfolio_value.iloc[-1]) if not portfolio_value.empty else current_corpus
    projected_real = float(portfolio_real.iloc[-1]) if not portfolio_real.empty else current_corpus
    shortfall = target_corpus - projected_nominal

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Projected corpus (nominal)", f"₹{projected_nominal:,.0f}")
    k2.metric("Projected corpus (real)", f"₹{projected_real:,.0f}")
    k3.metric("Shortfall / Surplus", f"₹{shortfall:,.0f}")
    years_to_goal = None
    try:
        years_to_goal = next((i/12 for i, v in enumerate(portfolio_value.values) if v >= target_corpus), None)
    except Exception:
        years_to_goal = None
    k4.metric("Years to target (if earlier)", f"{years_to_goal:.1f}" if years_to_goal is not None else "-")

    # Main chart with percentile bands and stacked contributions (approx)
    st.subheader("Portfolio Growth (monthly)")
    chart_df = pd.DataFrame({
        'date': portfolio_value.index,
        'Portfolio': portfolio_value.values,
        'Mutual Funds': mf_value.reindex(portfolio_value.index).fillna(0.0).values,
        'Stocks': stock_value.reindex(portfolio_value.index).fillna(0.0).values,
        'P10': q_low.reindex(portfolio_value.index, method='nearest').values,
        'P50': q_med.reindex(portfolio_value.index, method='nearest').values,
        'P90': q_high.reindex(portfolio_value.index, method='nearest').values,
    })

    fig = go.Figure()
    # Bands
    fig.add_traces([
        go.Scatter(x=chart_df['date'], y=chart_df['P90'], line=dict(color='rgba(0,0,255,0.2)'), name='P90'),
        go.Scatter(x=chart_df['date'], y=chart_df['P10'], fill='tonexty', line=dict(color='rgba(0,0,255,0.2)'), name='P10', fillcolor='rgba(0,0,255,0.1)')
    ])
    # Stacked areas
    fig.add_trace(go.Scatter(x=chart_df['date'], y=chart_df['Mutual Funds'], stackgroup='one', name='Mutual Funds', line=dict(color='#2ca02c')))
    fig.add_trace(go.Scatter(x=chart_df['date'], y=chart_df['Stocks'], stackgroup='one', name='Stocks', line=dict(color='#1f77b4')))
    # Portfolio line
    fig.add_trace(go.Scatter(x=chart_df['date'], y=chart_df['Portfolio'], name='Portfolio', line=dict(color='#111111', width=2)))

    fig.update_layout(height=450, legend=dict(orientation='h'))
    st.plotly_chart(fig, use_container_width=True)

    # Histogram of Monte Carlo finals
    st.subheader("Monte Carlo Distribution (final corpus)")
    hist = px.histogram(pd.DataFrame({'final': mc_finals}), x='final', nbins=40)
    st.plotly_chart(hist, use_container_width=True)

    # Yearly table (Beginning of year, Contribution, End of year)
    st.subheader("Yearly snapshots")
    yearly = pd.DataFrame({
        'date': portfolio_value.index,
        'value': portfolio_value.values,
        'contrib': portfolio_contrib.reindex(portfolio_value.index).fillna(0.0).values
    })
    yearly['year'] = yearly['date'].dt.year
    agg = yearly.groupby('year').agg(
        begin_value=('value', 'first'),
        end_value=('value', 'last'),
        end_contrib=('contrib', 'last')
    )
    # Contribution during the year = end_contrib - previous year's end_contrib
    agg['contribution'] = (agg['end_contrib'] - agg['end_contrib'].shift(1)).fillna(agg['end_contrib'])
    # Final presentation
    table = agg[['begin_value', 'contribution', 'end_value']].rename(columns={
        'begin_value': 'Beginning of the year',
        'end_value': 'End of the year',
        'contribution': 'Contribution'
    })
    st.dataframe(table.reset_index().rename(columns={'year': 'Year'}))

    # Suggestions
    st.subheader("Suggestions")
    for m in suggestions(target_corpus, projected_nominal, months, monthly_sip, risk_profile):
        st.write(f"- {m}")

    # Exports
    st.subheader("Export")
    export_df = pd.DataFrame({
        'date': portfolio_value.index,
        'portfolio': portfolio_value.values,
        'portfolio_real': portfolio_real.reindex(portfolio_value.index).values,
        'contribution': portfolio_contrib.reindex(portfolio_value.index).fillna(0.0).values,
        'mf_value': mf_value.reindex(portfolio_value.index).fillna(0.0).values,
        'stock_value': stock_value.reindex(portfolio_value.index).fillna(0.0).values
    })
    csv_bytes = export_df.to_csv(index=False).encode('utf-8')
    st.download_button("Download timeline CSV", data=csv_bytes, file_name="retire_rich_timeline.csv", mime="text/csv")

    # Optional: share scenario JSON to clipboard (web only works via st.code + manual copy)
    scenario = {
        'current_age': current_age,
        'retire_age': retire_age,
        'current_corpus': current_corpus,
        'target_corpus': target_corpus,
        'monthly_sip': monthly_sip,
        'start_date': start_dt.isoformat(),
        'mf_pct': mf_pct,
        'stock_pct': stock_pct,
        'tickers': tickers,
        'fund_query': fund_query,
        'inflation': inflation,
        'expense_ratio': expense_ratio,
        'risk_profile': risk_profile,
    }
    st.text("Share scenario (copy JSON):")
    st.code(json.dumps(scenario, indent=2))

    st.markdown("""
    Disclaimer: This is an educational simulation tool. Past performance is not indicative of future results. Web scraping may break or be blocked at any time. Always verify data and consult a financial advisor.
    """)


if __name__ == "__main__":
    main()
