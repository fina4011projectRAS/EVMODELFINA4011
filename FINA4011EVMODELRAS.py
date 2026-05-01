#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 30 19:45:28 2026

@author: ethanseverin
"""
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import altair as alt
from datetime import date

HIST_YEARS = 3

st.set_page_config(page_title="RAS Valuation Engine", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #fcfcfc 0%, #ffffff 100%);
    }
    h1, h2, h3 {
        color: #7f1d1d;
    }
    div[data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid rgba(127, 29, 29, 0.10);
        border-top: 3px solid #991b1b;
        border-radius: 12px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.04);
        padding: 0.75rem 1rem;
    }
    .avg-box {
        background: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 0.35rem 0.5rem;
        min-height: 66px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        margin-top: 0.25rem;
    }
    .avg-box .lbl {
        font-size: 0.68rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        line-height: 1.05;
        margin-bottom: 0.15rem;
    }
    .avg-box .val {
        font-size: 0.9rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.15;
    }
    .formula-note {
        font-size: 0.9rem;
        color: #4b5563;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("RAS Valuation Engine")
st.caption("A transparent DCF model with market data, five-year historical benchmarks, and explicit build schedules.")


# -----------------------------
# Helpers
# -----------------------------
def safe_div(a, b, default=np.nan):
    try:
        if b is None or pd.isna(b) or b == 0:
            return default
        if a is None or pd.isna(a):
            return default
        return a / b
    except Exception:
        return default


def to_mm(x):
    if x is None or pd.isna(x):
        return np.nan
    try:
        return float(x) / 1_000_000
    except Exception:
        return np.nan


def fmt_mm(x):
    if x is None or pd.isna(x):
        return "N/A"
    return f"${x:,.1f} mm"


def fmt_px(x):
    if x is None or pd.isna(x):
        return "N/A"
    return f"${x:,.2f}"


def fmt_pct(x, decimals=1):
    if x is None or pd.isna(x):
        return "N/A"
    return f"{x:.{decimals}%}"


def fmt_num(x, decimals=2):
    if x is None or pd.isna(x):
        return "N/A"
    return f"{x:,.{decimals}f}"


def fallback(value, default):
    try:
        if value is None or pd.isna(value):
            return default
    except Exception:
        pass
    return value


def avg_non_null(series, last_n=HIST_YEARS):
    if series is None:
        return np.nan
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if last_n is not None:
        s = s.tail(last_n)
    return s.mean() if not s.empty else np.nan


def make_datetime_naive(idx):
    idx = pd.to_datetime(idx, errors="coerce")
    try:
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
    except Exception:
        try:
            idx = idx.tz_convert(None)
        except Exception:
            pass
    return idx


def normalize_statement(df):
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    try:
        out.columns = make_datetime_naive(out.columns)
        out = out.loc[:, ~out.columns.isna()]
    except Exception:
        pass
    return out


def get_statement_row(df, candidates):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for candidate in candidates:
        if candidate in df.index:
            s = pd.to_numeric(df.loc[candidate], errors="coerce")
            try:
                s.index = make_datetime_naive(s.index)
                s = s[~s.index.isna()]
            except Exception:
                pass
            return s
    return pd.Series(dtype=float)


def sum_statement_rows(df, candidates):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    found = []
    for candidate in candidates:
        if candidate in df.index:
            s = pd.to_numeric(df.loc[candidate], errors="coerce")
            try:
                s.index = make_datetime_naive(s.index)
                s = s[~s.index.isna()]
            except Exception:
                pass
            found.append(s)
    if not found:
        return pd.Series(dtype=float)
    return pd.concat(found, axis=1).sum(axis=1, min_count=1)


def series_ratio(num, den):
    n = pd.to_numeric(num, errors="coerce")
    d = pd.to_numeric(den, errors="coerce").replace(0, np.nan)
    out = n / d
    return out.replace([np.inf, -np.inf], np.nan)


def series_growth(series):
    s = pd.to_numeric(series, errors="coerce")
    out = s.pct_change()
    return out.replace([np.inf, -np.inf], np.nan)


def get_close_series(df):
    if df is None or len(df) == 0:
        return pd.Series(dtype=float)
    out = None
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            out = df["Close"]
        elif "Adj Close" in df.columns.get_level_values(0):
            out = df["Adj Close"]
    else:
        if "Adj Close" in df.columns:
            out = df["Adj Close"]
        elif "Close" in df.columns:
            out = df["Close"]
    if out is None:
        return pd.Series(dtype=float)
    if isinstance(out, pd.DataFrame):
        out = out.iloc[:, 0]
    out = pd.to_numeric(out, errors="coerce").dropna()
    try:
        out.index = make_datetime_naive(out.index)
    except Exception:
        pass
    return out


def download_close_series(symbol, period="6y", interval="1mo", auto_adjust=True):
    try:
        data = yf.download(symbol, period=period, interval=interval, auto_adjust=auto_adjust, progress=False)
        return get_close_series(data)
    except Exception:
        return pd.Series(dtype=float)


def get_series_value_on_or_before(series, dates):
    if series is None or series.empty:
        return pd.Series(index=dates, dtype=float)

    s = series.copy().dropna().sort_index()
    s.index = make_datetime_naive(s.index)

    date_index = make_datetime_naive(pd.Index(dates))
    values = []
    for dt in date_index:
        if pd.isna(dt):
            values.append(np.nan)
            continue
        eligible = s[s.index <= dt]
        values.append(eligible.iloc[-1] if len(eligible) > 0 else np.nan)

    return pd.Series(values, index=date_index, dtype=float)


def format_benchmark(value, kind):
    if kind == "pct":
        return fmt_pct(value)
    if kind == "mm":
        return fmt_mm(value)
    if kind == "px":
        return fmt_px(value)
    return fmt_num(value)


def sidebar_benchmark_number_input(label, value, benchmark_value, benchmark_kind="pct", step=1.0, fmt="%.2f", help_text=None, min_value=None, max_value=None, key=None):
    c1, c2 = st.columns([3.1, 1.35])
    with c1:
        kwargs = {
            "label": label,
            "value": float(value),
            "step": step,
            "format": fmt,
            "help": help_text,
        }
        if min_value is not None:
            kwargs["min_value"] = min_value
        if max_value is not None:
            kwargs["max_value"] = max_value
        if key is not None:
            kwargs["key"] = key
        result = st.number_input(**kwargs)
    with c2:
        st.markdown(
            f"<div class='avg-box'><div class='lbl'>{HIST_YEARS}Y Avg</div><div class='val'>{format_benchmark(benchmark_value, benchmark_kind)}</div></div>",
            unsafe_allow_html=True,
        )
    return result


def build_formula_guide():
    return pd.DataFrame(
        {
            "Line Item": [
                "Revenue",
                "EBIT",
                "NOPAT",
                "CapEx",
                "D&A",
                "Ending PP&E",
                "NWC",
                "Change in NWC",
                "UFCF",
                "Cost of Equity",
                "After-Tax Cost of Debt",
                "WACC",
                "Terminal UFCF",
                "Terminal Value",
                "Enterprise Value",
                "Equity Value",
                "Intrinsic Value / Share",
            ],
            "Formula": [
                "Prior Revenue Ã— (1 + Revenue Growth)",
                "Revenue Ã— EBIT Margin",
                "EBIT Ã— (1 - Tax Rate)",
                "Revenue Ã— CapEx % Sales",
                "Beginning PP&E Ã— D&A % PP&E",
                "Beginning PP&E + CapEx - D&A",
                "Revenue Ã— NWC % Sales",
                "Current NWC - Prior NWC",
                "NOPAT + D&A - CapEx - Change in NWC",
                "Risk-Free Rate + Beta Ã— Equity Risk Premium",
                "Pre-Tax Cost of Debt Ã— (1 - Tax Rate)",
                "Equity Weight Ã— Cost of Equity + Debt Weight Ã— After-Tax Cost of Debt",
                "Final-Year UFCF Ã— (1 + Terminal Growth)",
                "Terminal UFCF / (WACC - Terminal Growth)",
                "PV of Explicit UFCF + PV of Terminal Value",
                "Enterprise Value - Debt + Cash",
                "Equity Value / Shares Outstanding",
            ],
        }
    )


def build_input_benchmark_table(company_data, selected_inputs):
    rows = [
        ("Current Revenue ($mm)", selected_inputs["revenue_mm"], company_data.get("revenue_5y_avg_mm"), "mm"),
        ("Revenue Growth", selected_inputs["revenue_growth"], company_data.get("revenue_growth_5y"), "pct"),
        ("EBIT Margin", selected_inputs["ebit_margin"], company_data.get("ebit_margin_5y"), "pct"),
        ("Tax Rate", selected_inputs["tax_rate"], company_data.get("tax_rate_5y"), "pct"),
        ("CapEx as % of Sales", selected_inputs["capex_pct_sales"], company_data.get("capex_pct_5y"), "pct"),
        ("D&A as % of PP&E", selected_inputs["da_pct_ppe"], company_data.get("da_pct_ppe_5y"), "pct"),
        ("NWC as % of Sales", selected_inputs["nwc_pct_sales"], company_data.get("nwc_pct_sales_5y"), "pct"),
        ("Risk-Free Rate", selected_inputs["risk_free_rate"], company_data.get("risk_free_rate_5y"), "pct"),
        ("Beta", selected_inputs["beta"], company_data.get("beta_5y"), "num"),
        ("Equity Risk Premium / MRP", selected_inputs["equity_risk_premium"], company_data.get("equity_risk_premium_5y"), "pct"),
        ("Pre-Tax Cost of Debt", selected_inputs["pre_tax_cost_of_debt"], company_data.get("pre_tax_cost_of_debt_5y"), "pct"),
        ("Debt % of Capital", selected_inputs["debt_weight"], company_data.get("debt_weight_5y"), "pct"),
        ("Terminal Growth", selected_inputs["terminal_growth"], company_data.get("terminal_growth_5y"), "pct"),
        ("Total Debt ($mm)", selected_inputs["debt_mm"], company_data.get("debt_5y_avg_mm"), "mm"),
        ("Cash ($mm)", selected_inputs["cash_mm"], company_data.get("cash_5y_avg_mm"), "mm"),
        ("Shares Outstanding (mm)", selected_inputs["shares_out_mm"], company_data.get("shares_5y_avg_mm"), "num"),
        ("Starting PP&E ($mm)", selected_inputs["ppe_start_mm"], company_data.get("ppe_5y_avg_mm"), "mm"),
    ]
    formatted = []
    for name, selected, avg5y, kind in rows:
        if kind == "pct":
            s_fmt, a_fmt = fmt_pct(selected), fmt_pct(avg5y)
        elif kind == "mm":
            s_fmt, a_fmt = fmt_mm(selected), fmt_mm(avg5y)
        else:
            s_fmt, a_fmt = fmt_num(selected), fmt_num(avg5y)
        formatted.append({"Input": name, "Selected": s_fmt, "5Y Average": a_fmt})
    return pd.DataFrame(formatted)


def format_display_df(df, money_cols=None, pct_cols=None, decimal_cols=None, shares_cols=None):
    out = df.copy()
    money_cols = money_cols or []
    pct_cols = pct_cols or []
    decimal_cols = decimal_cols or []
    shares_cols = shares_cols or []
    for col in out.columns:
        if col in money_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce").map(lambda x: "â€”" if pd.isna(x) else f"${x:,.1f}")
        elif col in pct_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce").map(lambda x: "â€”" if pd.isna(x) else f"{x:.1%}")
        elif col in decimal_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce").map(lambda x: "â€”" if pd.isna(x) else f"{x:,.3f}")
        elif col in shares_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce").map(lambda x: "â€”" if pd.isna(x) else f"{x:,.1f}")
    return out


def transpose_and_format(df, money_rows=None, pct_rows=None, decimal_rows=None, shares_rows=None):
    money_rows = money_rows or []
    pct_rows = pct_rows or []
    decimal_rows = decimal_rows or []
    shares_rows = shares_rows or []
    out = df.set_index("Year").T.copy().astype(object)
    for row_name in out.index:
        if row_name in money_rows:
            out.loc[row_name] = out.loc[row_name].map(lambda x: "â€”" if pd.isna(x) else f"${float(x):,.1f}")
        elif row_name in pct_rows:
            out.loc[row_name] = out.loc[row_name].map(lambda x: "â€”" if pd.isna(x) else f"{float(x):.1%}")
        elif row_name in decimal_rows:
            out.loc[row_name] = out.loc[row_name].map(lambda x: "â€”" if pd.isna(x) else f"{float(x):,.3f}")
        elif row_name in shares_rows:
            out.loc[row_name] = out.loc[row_name].map(lambda x: "â€”" if pd.isna(x) else f"{float(x):,.1f}")
        else:
            out.loc[row_name] = out.loc[row_name].map(lambda x: "â€”" if pd.isna(x) else str(x))
    return out


def render_schedule_table(df, formula_map, money_rows=None, pct_rows=None, decimal_rows=None, shares_rows=None):
    table = transpose_and_format(
        df,
        money_rows=money_rows,
        pct_rows=pct_rows,
        decimal_rows=decimal_rows,
        shares_rows=shares_rows,
    )
    table.insert(0, "Formula", [formula_map.get(idx, "") for idx in table.index])
    table = table.reset_index().rename(columns={"index": "Line Item"})
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Line Item": st.column_config.TextColumn("Line Item", width="medium"),
            "Formula": st.column_config.TextColumn("How Calculated", width="large"),
        },
    )


def combine_hist_and_proj(hist_df, proj_df, cols):
    hist_part = pd.DataFrame(columns=["Year"] + cols)
    if hist_df is not None and not hist_df.empty:
        hist_part = hist_df.copy()
        for col in cols:
            if col not in hist_part.columns:
                hist_part[col] = np.nan
        hist_part = hist_part[["Year"] + cols]
    proj_part = proj_df.copy()
    for col in cols:
        if col not in proj_part.columns:
            proj_part[col] = np.nan
    proj_part = proj_part[["Year"] + cols]
    return pd.concat([hist_part, proj_part], ignore_index=True)


def make_chart(combined_df, metrics, title):
    chart_df = combined_df.copy()
    chart_df["Period Type"] = chart_df["Year"].apply(lambda x: "Historical" if str(x).endswith("A") else "Projected")
    sort_order = chart_df["Year"].tolist()
    melted = chart_df.melt(id_vars=["Year", "Period Type"], value_vars=metrics, var_name="Metric", value_name="Value").dropna()
    color_scale = alt.Scale(domain=metrics, range=["#7f1d1d", "#b91c1c", "#dc2626", "#ef4444", "#f87171"][: len(metrics)])
    chart = alt.Chart(melted).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("Year:N", sort=sort_order, title="Year"),
        y=alt.Y("Value:Q", title="$mm"),
        color=alt.Color("Metric:N", scale=color_scale, legend=alt.Legend(orient="bottom")),
        strokeDash=alt.StrokeDash("Period Type:N", scale=alt.Scale(domain=["Historical", "Projected"], range=[[1, 0], [6, 4]])),
        tooltip=[alt.Tooltip("Year:N"), alt.Tooltip("Metric:N"), alt.Tooltip("Period Type:N"), alt.Tooltip("Value:Q", format=",.1f", title="$mm")],
    ).properties(height=340, title=title)
    st.altair_chart(chart, use_container_width=True)


# -----------------------------
# Macro and company data
# -----------------------------
def get_macro_assumptions(ticker):
    assumptions = {
        "risk_free_rate_5y": 0.04,
        "equity_risk_premium_5y": 0.055,
        "beta_5y": 1.0,
        "terminal_growth_5y": 0.025,
    }

    try:
        tnx = download_close_series("^TNX", period="6y", interval="1mo", auto_adjust=True) / 100
        assumptions["risk_free_rate_5y"] = fallback(avg_non_null(tnx.tail(60)), assumptions["risk_free_rate_5y"])
    except Exception:
        pass

    try:
        spx = download_close_series("^GSPC", period="6y", interval="1mo", auto_adjust=True)
        tnx = download_close_series("^TNX", period="6y", interval="1mo", auto_adjust=True) / 100
        if not spx.empty and not tnx.empty:
            spx_ret = spx.pct_change()
            rf_m = (tnx / 12).reindex(spx_ret.index).ffill()
            excess = (spx_ret - rf_m).dropna().tail(60)
            assumptions["equity_risk_premium_5y"] = fallback(excess.mean() * 12, assumptions["equity_risk_premium_5y"])
    except Exception:
        pass

    try:
        stock_w = download_close_series(ticker, period="6y", interval="1wk", auto_adjust=True)
        spx_w = download_close_series("^GSPC", period="6y", interval="1wk", auto_adjust=True)
        aligned = pd.concat([stock_w.pct_change().rename("stock"), spx_w.pct_change().rename("market")], axis=1).dropna().tail(260)
        if len(aligned) > 20 and aligned["market"].var() not in [0, np.nan]:
            assumptions["beta_5y"] = fallback(aligned["stock"].cov(aligned["market"]) / aligned["market"].var(), assumptions["beta_5y"])
    except Exception:
        pass

    try:
        cpi = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL")
        cpi["DATE"] = pd.to_datetime(cpi["DATE"])
        cpi["CPIAUCSL"] = pd.to_numeric(cpi["CPIAUCSL"], errors="coerce")
        cpi = cpi.dropna()
        cpi["YoY"] = cpi["CPIAUCSL"].pct_change(12)
        assumptions["terminal_growth_5y"] = fallback(avg_non_null(cpi["YoY"].tail(60)), assumptions["terminal_growth_5y"])
    except Exception:
        pass

    return assumptions


def get_company_package(ticker):
    stock = yf.Ticker(ticker)
    info = stock.info if hasattr(stock, "info") else {}

    income_stmt = normalize_statement(getattr(stock, "income_stmt", pd.DataFrame()))
    if income_stmt.empty:
        income_stmt = normalize_statement(getattr(stock, "financials", pd.DataFrame()))

    balance_sheet = normalize_statement(getattr(stock, "balance_sheet", pd.DataFrame()))

    cashflow = normalize_statement(getattr(stock, "cashflow", pd.DataFrame()))
    if cashflow.empty:
        cashflow = normalize_statement(getattr(stock, "cash_flow", pd.DataFrame()))

    revenue = get_statement_row(income_stmt, ["Total Revenue", "Operating Revenue"])
    ebit = get_statement_row(income_stmt, ["EBIT", "Operating Income"])
    pretax_income = get_statement_row(income_stmt, ["Pretax Income", "Pre Tax Income"])
    tax_provision = get_statement_row(income_stmt, ["Tax Provision", "Income Tax Expense"])
    interest_expense = get_statement_row(income_stmt, ["Interest Expense", "Interest Expense Non Operating", "Net Interest Income"]).abs()
    diluted_shares = get_statement_row(income_stmt, ["Diluted Average Shares", "Diluted Average Shares Outstanding", "Diluted Weighted Average Shares", "Basic Average Shares", "Basic Average Shares Outstanding"])

    da = get_statement_row(cashflow, ["Depreciation And Amortization", "Depreciation", "Depreciation Amortization Depletion"]).abs()
    capex = get_statement_row(cashflow, ["Capital Expenditure", "Capital Expenditures"]).abs()

    ppe = get_statement_row(balance_sheet, ["Net PPE", "Property Plant Equipment", "Gross PPE", "Net Tangible Assets"])
    current_assets = get_statement_row(balance_sheet, ["Current Assets", "Total Current Assets"])
    current_liab = get_statement_row(balance_sheet, ["Current Liabilities", "Total Current Liabilities"])
    cash_bal = get_statement_row(balance_sheet, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "Cash And Short Term Investments", "Cash"])

    total_debt = get_statement_row(balance_sheet, ["Total Debt"])
    if total_debt.empty:
        current_debt = sum_statement_rows(balance_sheet, ["Current Debt", "Current Debt And Capital Lease Obligation", "Current Capital Lease Obligation"])
        long_term_debt = sum_statement_rows(balance_sheet, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Capital Lease Obligation"])
        total_debt = current_debt.add(long_term_debt, fill_value=0)

    hist = pd.concat(
        [
            revenue.rename("Revenue"),
            ebit.rename("EBIT"),
            pretax_income.rename("Pretax Income"),
            tax_provision.rename("Tax Provision"),
            interest_expense.rename("Interest Expense"),
            da.rename("D&A"),
            capex.rename("CapEx"),
            ppe.rename("Ending PP&E"),
            current_assets.rename("Current Assets"),
            current_liab.rename("Current Liabilities"),
            cash_bal.rename("Cash"),
            total_debt.rename("Total Debt"),
            diluted_shares.rename("Diluted Shares"),
        ],
        axis=1,
    ).sort_index().tail(HIST_YEARS).copy()

    if not hist.empty:
        hist["NWC"] = hist["Current Assets"] - hist["Current Liabilities"] - hist["Cash"]
        hist["Beginning PP&E"] = hist["Ending PP&E"].shift(1)
        hist.loc[hist.index[0], "Beginning PP&E"] = hist.iloc[0]["Ending PP&E"]
        hist["Average Debt"] = (hist["Total Debt"] + hist["Total Debt"].shift(1)) / 2
        hist.loc[hist.index[0], "Average Debt"] = hist.iloc[0]["Total Debt"]
        hist["Prior Revenue"] = hist["Revenue"].shift(1)
        hist["Prior NWC"] = hist["NWC"].shift(1)
        hist["Change in NWC"] = hist["NWC"].diff()
        hist["Year"] = hist.index.year.astype(str) + "A"

        hist["Revenue Growth"] = series_growth(hist["Revenue"])
        hist["EBIT Margin"] = series_ratio(hist["EBIT"], hist["Revenue"])
        hist["Tax Rate"] = series_ratio(hist["Tax Provision"].abs(), hist["Pretax Income"].abs()).clip(0, 0.50)
        hist["CapEx % Sales"] = series_ratio(hist["CapEx"], hist["Revenue"])
        hist["D&A % PP&E"] = series_ratio(hist["D&A"], hist["Beginning PP&E"])
        hist["NWC % Sales"] = series_ratio(hist["NWC"], hist["Revenue"])
        hist["Pre-Tax Cost of Debt"] = series_ratio(hist["Interest Expense"].abs(), hist["Average Debt"]).clip(0, 0.25)

        try:
            px_hist = stock.history(period="10y", interval="1d", auto_adjust=False)
            px_series = pd.to_numeric(px_hist["Close"], errors="coerce").dropna()
        except Exception:
            px_series = pd.Series(dtype=float)

        year_end_price = get_series_value_on_or_before(px_series, hist.index)
        hist["Year-End Price"] = year_end_price.values

        shares_current = info.get("sharesOutstanding")
        if hist["Diluted Shares"].isna().all() and shares_current:
            hist["Diluted Shares"] = shares_current

        hist["Market Cap Proxy"] = hist["Year-End Price"] * hist["Diluted Shares"]
        hist["Debt % Capital"] = series_ratio(hist["Total Debt"], hist["Total Debt"] + hist["Market Cap Proxy"]).clip(0, 0.95)
        hist["NOPAT"] = hist["EBIT"] * (1 - hist["Tax Rate"].fillna(0.21))
        hist["UFCF"] = hist["NOPAT"] + hist["D&A"] - hist["CapEx"] - hist["Change in NWC"].fillna(0)

        money_cols = ["Revenue", "EBIT", "Pretax Income", "Tax Provision", "Interest Expense", "D&A", "CapEx", "Ending PP&E", "Current Assets", "Current Liabilities", "Cash", "Total Debt", "NWC", "Beginning PP&E", "Average Debt", "Prior Revenue", "Prior NWC", "Change in NWC", "Market Cap Proxy", "NOPAT", "UFCF"]
        for col in money_cols:
            hist[col] = hist[col].apply(to_mm)
        hist["Diluted Shares (mm)"] = hist["Diluted Shares"].apply(to_mm)

    current_price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    market_cap_raw = info.get("marketCap")
    debt_raw = info.get("totalDebt", 0) or 0
    cash_raw = info.get("totalCash", 0) or 0
    shares_out_raw = info.get("sharesOutstanding")
    beta_info = info.get("beta")
    company_name = info.get("shortName", ticker.upper())

    debt_weight_current = np.nan
    equity_weight_current = np.nan
    if (market_cap_raw or 0) + (debt_raw or 0) > 0:
        debt_weight_current = (debt_raw or 0) / ((market_cap_raw or 0) + (debt_raw or 0))
        equity_weight_current = 1 - debt_weight_current

    macro = get_macro_assumptions(ticker)
    latest_hist = hist.iloc[-1] if not hist.empty else pd.Series(dtype=float)

    company_data = {
        "company_name": company_name,
        "current_price": current_price,
        "market_cap_mm": to_mm(market_cap_raw),
        "revenue_mm": fallback(latest_hist.get("Revenue"), 1000.0),
        "ppe_mm": fallback(latest_hist.get("Ending PP&E"), 250.0),
        "debt_mm": fallback(to_mm(debt_raw), fallback(latest_hist.get("Total Debt"), 0.0)),
        "cash_mm": fallback(to_mm(cash_raw), fallback(latest_hist.get("Cash"), 0.0)),
        "shares_out_mm": fallback(to_mm(shares_out_raw), fallback(latest_hist.get("Diluted Shares (mm)"), 100.0)),

        "revenue_5y_avg_mm": fallback(avg_non_null(hist["Revenue"]) if not hist.empty else np.nan, fallback(latest_hist.get("Revenue"), 1000.0)),
        "ppe_5y_avg_mm": fallback(avg_non_null(hist["Ending PP&E"]) if not hist.empty else np.nan, fallback(latest_hist.get("Ending PP&E"), 250.0)),
        "debt_5y_avg_mm": fallback(avg_non_null(hist["Total Debt"]) if not hist.empty else np.nan, fallback(to_mm(debt_raw), 0.0)),
        "cash_5y_avg_mm": fallback(avg_non_null(hist["Cash"]) if not hist.empty else np.nan, fallback(to_mm(cash_raw), 0.0)),
        "shares_5y_avg_mm": fallback(avg_non_null(hist["Diluted Shares (mm)"]) if not hist.empty else np.nan, fallback(to_mm(shares_out_raw), 100.0)),

        "revenue_growth_5y": fallback(avg_non_null(hist["Revenue Growth"]) if not hist.empty else np.nan, 0.05),
        "ebit_margin_5y": fallback(avg_non_null(hist["EBIT Margin"]) if not hist.empty else np.nan, 0.15),
        "tax_rate_5y": fallback(avg_non_null(hist["Tax Rate"]) if not hist.empty else np.nan, 0.21),
        "capex_pct_5y": fallback(avg_non_null(hist["CapEx % Sales"]) if not hist.empty else np.nan, 0.04),
        "da_pct_ppe_5y": fallback(avg_non_null(hist["D&A % PP&E"]) if not hist.empty else np.nan, 0.10),
        "nwc_pct_sales_5y": fallback(avg_non_null(hist["NWC % Sales"]) if not hist.empty else np.nan, 0.02),

        "risk_free_rate_5y": fallback(macro["risk_free_rate_5y"], 0.04),
        "beta_5y": fallback(macro["beta_5y"], fallback(beta_info, 1.0)),
        "equity_risk_premium_5y": fallback(macro["equity_risk_premium_5y"], 0.055),
        "pre_tax_cost_of_debt_5y": fallback(avg_non_null(hist["Pre-Tax Cost of Debt"]) if not hist.empty else np.nan, 0.055),
        "debt_weight_5y": fallback(avg_non_null(hist["Debt % Capital"]) if not hist.empty else np.nan, fallback(debt_weight_current, 0.20)),
        "equity_weight_5y": 1 - fallback(avg_non_null(hist["Debt % Capital"]) if not hist.empty else np.nan, fallback(debt_weight_current, 0.20)),
        "terminal_growth_5y": fallback(macro["terminal_growth_5y"], 0.025),

        "beta_current": fallback(beta_info, 1.0),
        "debt_weight_current": fallback(debt_weight_current, 0.20),
        "equity_weight_current": fallback(equity_weight_current, 0.80),
    }

    return company_data, hist


# -----------------------------
# DCF engine
# -----------------------------
def run_dcf(revenue_mm, revenue_growth, ebit_margin, tax_rate, capex_pct_sales, da_pct_ppe, nwc_pct_sales, ppe_start_mm, wacc, terminal_growth, years, debt_mm, cash_mm, shares_out_mm, start_year):
    if terminal_growth >= wacc:
        raise ValueError("Terminal growth must be less than WACC.")

    rows = []
    beginning_ppe = ppe_start_mm if ppe_start_mm and ppe_start_mm > 0 else revenue_mm * 0.25
    prior_revenue = revenue_mm
    prior_nwc = revenue_mm * nwc_pct_sales

    for i in range(years):
        year = f"{start_year + i}E"
        projected_revenue = prior_revenue * (1 + revenue_growth)
        ebit = projected_revenue * ebit_margin
        nopat = ebit * (1 - tax_rate)
        capex = projected_revenue * capex_pct_sales
        da = beginning_ppe * da_pct_ppe
        ending_ppe = beginning_ppe + capex - da
        nwc = projected_revenue * nwc_pct_sales
        change_nwc = nwc - prior_nwc
        ufcf = nopat + da - capex - change_nwc
        discount_factor = 1 / ((1 + wacc) ** (i + 1))
        pv_ufcf = ufcf * discount_factor

        rows.append(
            {
                "Year": year,
                "Prior Revenue": prior_revenue,
                "Revenue Growth": revenue_growth,
                "Revenue": projected_revenue,
                "EBIT Margin": ebit_margin,
                "EBIT": ebit,
                "Tax Rate": tax_rate,
                "NOPAT": nopat,
                "Beginning PP&E": beginning_ppe,
                "CapEx % Sales": capex_pct_sales,
                "CapEx": capex,
                "D&A % PP&E": da_pct_ppe,
                "D&A": da,
                "Ending PP&E": ending_ppe,
                "Prior NWC": prior_nwc,
                "NWC % Sales": nwc_pct_sales,
                "NWC": nwc,
                "Change in NWC": change_nwc,
                "UFCF": ufcf,
                "Discount Factor": discount_factor,
                "PV of UFCF": pv_ufcf,
            }
        )

        prior_revenue = projected_revenue
        prior_nwc = nwc
        beginning_ppe = ending_ppe

    df = pd.DataFrame(rows)
    terminal_ufcf = df.iloc[-1]["UFCF"] * (1 + terminal_growth)
    terminal_value = terminal_ufcf / (wacc - terminal_growth)
    pv_terminal_value = terminal_value / ((1 + wacc) ** years)
    pv_explicit = df["PV of UFCF"].sum()
    enterprise_value = pv_explicit + pv_terminal_value
    equity_value = enterprise_value - debt_mm + cash_mm
    intrinsic_value_per_share = equity_value / shares_out_mm if shares_out_mm and shares_out_mm > 0 else np.nan

    ev_bridge = pd.DataFrame(
        {
            "Step": ["PV of Explicit Forecast UFCF", "PV of Terminal Value", "Enterprise Value", "Less: Total Debt", "Add: Cash", "Equity Value", "Shares Outstanding (mm)", "Intrinsic Value / Share"],
            "Formula": ["Sum of PV of UFCF", "Terminal Value / (1 + WACC)^n", "PV of Explicit Forecast UFCF + PV of Terminal Value", "Input", "Input", "Enterprise Value - Debt + Cash", "Input", "Equity Value / Shares Outstanding"],
            "Value": [pv_explicit, pv_terminal_value, enterprise_value, -debt_mm, cash_mm, equity_value, shares_out_mm, intrinsic_value_per_share],
        }
    )

    return {
        "projection": df,
        "terminal_ufcf": terminal_ufcf,
        "terminal_value": terminal_value,
        "pv_terminal_value": pv_terminal_value,
        "pv_explicit": pv_explicit,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "intrinsic_value_per_share": intrinsic_value_per_share,
        "ev_bridge": ev_bridge,
    }


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Inputs")
ticker = st.sidebar.text_input("Ticker", value="AAPL", help="Enter the public stock ticker to pull market data and financial statement history.").upper()

if "loaded_ticker" not in st.session_state:
    st.session_state.loaded_ticker = None
if "company_data" not in st.session_state:
    st.session_state.company_data = None
if "historical_data" not in st.session_state:
    st.session_state.historical_data = pd.DataFrame()

if st.sidebar.button("Load Company Data"):
    try:
        company_data, historical_data = get_company_package(ticker)
        st.session_state.company_data = company_data
        st.session_state.historical_data = historical_data
        st.session_state.loaded_ticker = ticker
        st.sidebar.success(f"Loaded {ticker}")
    except Exception as e:
        st.sidebar.error(f"Could not load ticker data: {e}")

company_data = st.session_state.company_data if st.session_state.loaded_ticker == ticker else None
historical_data = st.session_state.historical_data if st.session_state.loaded_ticker == ticker else pd.DataFrame()

default_revenue_mm = company_data["revenue_5y_avg_mm"] if company_data else 1000.0
default_growth = (company_data["revenue_growth_5y"] * 100) if company_data else 5.0
default_margin = (company_data["ebit_margin_5y"] * 100) if company_data else 15.0
default_tax = (company_data["tax_rate_5y"] * 100) if company_data else 21.0
default_capex = (company_data["capex_pct_5y"] * 100) if company_data else 4.0
default_da = (company_data["da_pct_ppe_5y"] * 100) if company_data else 10.0
default_nwc = (company_data["nwc_pct_sales_5y"] * 100) if company_data else 2.0

default_rf = (company_data["risk_free_rate_5y"] * 100) if company_data else 4.0
default_beta = company_data["beta_5y"] if company_data else 1.0
default_erp = (company_data["equity_risk_premium_5y"] * 100) if company_data else 5.5
default_pre_tax_cod = (company_data["pre_tax_cost_of_debt_5y"] * 100) if company_data else 5.5
default_debt_weight = (company_data["debt_weight_5y"] * 100) if company_data else 20.0
default_terminal_growth = (company_data["terminal_growth_5y"] * 100) if company_data else 2.5

default_debt_mm = company_data["debt_5y_avg_mm"] if company_data else 0.0
default_cash_mm = company_data["cash_5y_avg_mm"] if company_data else 0.0
default_shares_mm = company_data["shares_5y_avg_mm"] if company_data else 100.0
default_ppe_mm = company_data["ppe_5y_avg_mm"] if company_data else 250.0

with st.sidebar.expander("Operating Assumptions", expanded=True):
    revenue_mm = sidebar_benchmark_number_input("Current Revenue ($mm)", fallback(default_revenue_mm, 1000.0), company_data.get("revenue_5y_avg_mm") if company_data else np.nan, benchmark_kind="mm", step=50.0, fmt="%.2f", help_text="Base-year revenue used to start the forecast.")
    revenue_growth = sidebar_benchmark_number_input("Revenue Growth (%)", fallback(default_growth, 5.0), company_data.get("revenue_growth_5y") if company_data else np.nan, benchmark_kind="pct", step=0.5, fmt="%.2f", help_text="Annual top-line growth assumption during the forecast period.") / 100
    ebit_margin = sidebar_benchmark_number_input("EBIT Margin (%)", fallback(default_margin, 15.0), company_data.get("ebit_margin_5y") if company_data else np.nan, benchmark_kind="pct", step=0.5, fmt="%.2f", help_text="Operating margin before interest and taxes, shown as a percent of revenue.") / 100
    tax_rate = sidebar_benchmark_number_input("Tax Rate (%)", fallback(default_tax, 21.0), company_data.get("tax_rate_5y") if company_data else np.nan, benchmark_kind="pct", step=0.5, fmt="%.2f", help_text="Tax rate applied to EBIT to derive NOPAT.") / 100
    capex_pct_sales = sidebar_benchmark_number_input("CapEx as % of Sales (%)", fallback(default_capex, 4.0), company_data.get("capex_pct_5y") if company_data else np.nan, benchmark_kind="pct", step=0.25, fmt="%.2f", help_text="Capital expenditures as a percent of revenue.") / 100
    da_pct_ppe = sidebar_benchmark_number_input("D&A as % of PP&E (%)", fallback(default_da, 10.0), company_data.get("da_pct_ppe_5y") if company_data else np.nan, benchmark_kind="pct", step=0.25, fmt="%.2f", help_text="Depreciation and amortization rate applied to beginning PP&E.") / 100
    nwc_pct_sales = sidebar_benchmark_number_input("NWC as % of Sales (%)", fallback(default_nwc, 2.0), company_data.get("nwc_pct_sales_5y") if company_data else np.nan, benchmark_kind="pct", step=0.25, fmt="%.2f", help_text="Net working capital as a percent of sales.") / 100

with st.sidebar.expander("Cost of Capital", expanded=True):
    risk_free_rate = sidebar_benchmark_number_input("Risk-Free Rate (%)", fallback(default_rf, 4.0), company_data.get("risk_free_rate_5y") if company_data else np.nan, benchmark_kind="pct", step=0.25, fmt="%.2f", help_text="Five-year average proxy from the 10Y Treasury yield.") / 100
    beta = sidebar_benchmark_number_input("Beta", fallback(default_beta, 1.0), company_data.get("beta_5y") if company_data else np.nan, benchmark_kind="num", step=0.05, fmt="%.2f", help_text="Five-year weekly beta vs. the S&P 500.")
    equity_risk_premium = sidebar_benchmark_number_input("Equity Risk Premium / MRP (%)", fallback(default_erp, 5.5), company_data.get("equity_risk_premium_5y") if company_data else np.nan, benchmark_kind="pct", step=0.25, fmt="%.2f", help_text="Five-year average annualized S&P 500 excess return over the risk-free rate.") / 100
    pre_tax_cost_of_debt = sidebar_benchmark_number_input("Pre-Tax Cost of Debt (%)", fallback(default_pre_tax_cod, 5.5), company_data.get("pre_tax_cost_of_debt_5y") if company_data else np.nan, benchmark_kind="pct", step=0.25, fmt="%.2f", help_text="Five-year average interest expense divided by average debt.") / 100
    debt_weight_pct = sidebar_benchmark_number_input("Debt % of Capital", fallback(default_debt_weight, 20.0), company_data.get("debt_weight_5y") if company_data else np.nan, benchmark_kind="pct", step=1.0, fmt="%.2f", min_value=0.0, max_value=95.0, help_text="Five-year average debt divided by debt plus market cap proxy.")

debt_weight = debt_weight_pct / 100
equity_weight = 1 - debt_weight
cost_of_equity = risk_free_rate + beta * equity_risk_premium
after_tax_cost_of_debt = pre_tax_cost_of_debt * (1 - tax_rate)
wacc = equity_weight * cost_of_equity + debt_weight * after_tax_cost_of_debt

with st.sidebar.expander("Forecast Setup", expanded=True):
    terminal_growth = sidebar_benchmark_number_input("Terminal Growth (%)", fallback(default_terminal_growth, 2.5), company_data.get("terminal_growth_5y") if company_data else np.nan, benchmark_kind="pct", step=0.25, fmt="%.2f", help_text="Five-year average inflation proxy from CPI.") / 100
    years = st.slider("Projection Years", 3, 10, 5)

with st.sidebar.expander("EV to Equity Bridge", expanded=True):
    debt_mm = sidebar_benchmark_number_input("Total Debt ($mm)", fallback(default_debt_mm, 0.0), company_data.get("debt_5y_avg_mm") if company_data else np.nan, benchmark_kind="mm", step=50.0, fmt="%.2f", help_text="Total debt used to bridge enterprise value to equity value.")
    cash_mm = sidebar_benchmark_number_input("Cash ($mm)", fallback(default_cash_mm, 0.0), company_data.get("cash_5y_avg_mm") if company_data else np.nan, benchmark_kind="mm", step=50.0, fmt="%.2f", help_text="Cash added back when moving from enterprise value to equity value.")
    shares_out_mm = sidebar_benchmark_number_input("Shares Outstanding (mm)", fallback(default_shares_mm, 100.0), company_data.get("shares_5y_avg_mm") if company_data else np.nan, benchmark_kind="num", step=1.0, fmt="%.2f", help_text="Diluted shares outstanding used to calculate intrinsic value per share.")
    ppe_start_mm = sidebar_benchmark_number_input("Starting PP&E ($mm)", fallback(default_ppe_mm, 250.0), company_data.get("ppe_5y_avg_mm") if company_data else np.nan, benchmark_kind="mm", step=50.0, fmt="%.2f", help_text="Beginning PP&E balance used to seed the forecast schedule.")

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Equity % of Capital:** {equity_weight:.1%}")
st.sidebar.markdown(f"**Cost of Equity:** {cost_of_equity:.1%}")
st.sidebar.markdown(f"**After-Tax Cost of Debt:** {after_tax_cost_of_debt:.1%}")
st.sidebar.markdown(f"**WACC:** {wacc:.1%}")


# -----------------------------
# Run model
# -----------------------------
try:
    if not historical_data.empty:
        latest_actual_year = int(str(historical_data.iloc[-1]["Year"])[:4])
        start_forecast_year = latest_actual_year + 1
    else:
        start_forecast_year = date.today().year

    results = run_dcf(
        revenue_mm=revenue_mm,
        revenue_growth=revenue_growth,
        ebit_margin=ebit_margin,
        tax_rate=tax_rate,
        capex_pct_sales=capex_pct_sales,
        da_pct_ppe=da_pct_ppe,
        nwc_pct_sales=nwc_pct_sales,
        ppe_start_mm=ppe_start_mm,
        wacc=wacc,
        terminal_growth=terminal_growth,
        years=years,
        debt_mm=debt_mm,
        cash_mm=cash_mm,
        shares_out_mm=shares_out_mm,
        start_year=start_forecast_year,
    )

    projection = results["projection"]
    intrinsic_value = results["intrinsic_value_per_share"]
    current_price = company_data["current_price"] if company_data else None
    company_name = company_data["company_name"] if company_data else ticker

    if not historical_data.empty:
        historical_display = historical_data.copy()
        if "Tax Rate" not in historical_display.columns:
            historical_display["Tax Rate"] = np.nan
        historical_display["NOPAT"] = historical_display["EBIT"] * (1 - historical_display["Tax Rate"].fillna(tax_rate))
        historical_display["UFCF"] = historical_display["NOPAT"] + historical_display["D&A"] - historical_display["CapEx"] - historical_display["Change in NWC"].fillna(0)
        historical_display["Discount Factor"] = np.nan
        historical_display["PV of UFCF"] = np.nan
    else:
        historical_display = pd.DataFrame()

    upside_downside = None
    if current_price and intrinsic_value and not pd.isna(intrinsic_value):
        upside_downside = intrinsic_value / current_price - 1

    st.subheader(f"Valuation Overview: {company_name}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Enterprise Value", fmt_mm(results["enterprise_value"]))
    c2.metric("Equity Value", fmt_mm(results["equity_value"]))
    c3.metric("Implied WACC", f"{wacc:.1%}")
    c4.metric("Intrinsic Value / Share", fmt_px(intrinsic_value))
    c5.metric("Current Market Price", fmt_px(current_price), f"{upside_downside:.1%} vs. market" if upside_downside is not None else None)

    if current_price and upside_downside is not None:
        if upside_downside > 0:
            st.success(f"The stock appears undervalued by approximately {upside_downside:.1%} based on the current assumptions.")
        else:
            st.warning(f"The stock appears overvalued by approximately {abs(upside_downside):.1%} based on the current assumptions.")

    if not historical_display.empty:
        st.info("3-year historical actuals are shown with 'A' labels, and forward projections are shown with 'E' labels.")
    else:
        st.info("Historical statement data was not available for this ticker, so the model is running on forecast assumptions only.")

    selected_inputs = {
        "revenue_mm": revenue_mm,
        "revenue_growth": revenue_growth,
        "ebit_margin": ebit_margin,
        "tax_rate": tax_rate,
        "capex_pct_sales": capex_pct_sales,
        "da_pct_ppe": da_pct_ppe,
        "nwc_pct_sales": nwc_pct_sales,
        "risk_free_rate": risk_free_rate,
        "beta": beta,
        "equity_risk_premium": equity_risk_premium,
        "pre_tax_cost_of_debt": pre_tax_cost_of_debt,
        "debt_weight": debt_weight,
        "terminal_growth": terminal_growth,
        "debt_mm": debt_mm,
        "cash_mm": cash_mm,
        "shares_out_mm": shares_out_mm,
        "ppe_start_mm": ppe_start_mm,
    }

    tab_summary, tab_builds, tab_charts, tab_assumptions = st.tabs(["Summary", "Build Schedules", "Charts", "Assumptions"])

    with tab_summary:
        left, right = st.columns(2)
        with left:
            st.subheader("Valuation Bridge ($mm)")
            bridge_df = results["ev_bridge"].copy()
            bridge_df["Displayed Value"] = bridge_df.apply(lambda row: f"{row['Value']:,.1f}" if row["Step"] == "Shares Outstanding (mm)" else (f"${row['Value']:,.2f}" if row["Step"] == "Intrinsic Value / Share" else f"${row['Value']:,.1f}"), axis=1)
            st.dataframe(bridge_df[["Step", "Formula", "Displayed Value"]], use_container_width=True, hide_index=True)

        with right:
            st.subheader("Cost of Capital")
            coc_df = pd.DataFrame(
                {
                    "Item": ["Risk-Free Rate", "Beta", "Equity Risk Premium / MRP", "Cost of Equity (CAPM)", "Pre-Tax Cost of Debt", "After-Tax Cost of Debt", "Debt Weight", "Equity Weight", "WACC"],
                    "Value": [f"{risk_free_rate:.1%}", f"{beta:.2f}", f"{equity_risk_premium:.1%}", f"{cost_of_equity:.1%}", f"{pre_tax_cost_of_debt:.1%}", f"{after_tax_cost_of_debt:.1%}", f"{debt_weight:.1%}", f"{equity_weight:.1%}", f"{wacc:.1%}"],
                    "Calculation": ["Input", "Input", "Input", "Risk-Free Rate + Beta Ã— ERP", "Input", "Pre-Tax Cost of Debt Ã— (1 - Tax Rate)", "Input", "1 - Debt Weight", "Equity Weight Ã— CoE + Debt Weight Ã— After-Tax CoD"],
                }
            )
            st.dataframe(coc_df, use_container_width=True, hide_index=True)

    with tab_builds:
        build_tab1, build_tab2, build_tab3, build_tab4, build_tab5 = st.tabs(["Income Statement", "PP&E / CapEx", "Working Capital", "FCF Build", "EV Build"])

        with build_tab1:
            income_cols = ["Prior Revenue", "Revenue Growth", "Revenue", "EBIT Margin", "EBIT", "Tax Rate", "NOPAT"]
            hist_income = historical_display[["Year", "Prior Revenue", "Revenue Growth", "Revenue", "EBIT Margin", "EBIT", "Tax Rate", "NOPAT"]].copy() if not historical_display.empty else pd.DataFrame(columns=["Year"] + income_cols)
            combined_income = combine_hist_and_proj(hist_income, projection, income_cols)
            income_formulas = {
                "Prior Revenue": "Previous year's revenue.",
                "Revenue Growth": "User-selected annual growth assumption.",
                "Revenue": "Prior Revenue Ã— (1 + Revenue Growth)",
                "EBIT Margin": "User-selected operating margin assumption.",
                "EBIT": "Revenue Ã— EBIT Margin",
                "Tax Rate": "User-selected tax rate assumption.",
                "NOPAT": "EBIT Ã— (1 - Tax Rate)",
            }
            render_schedule_table(
                combined_income,
                income_formulas,
                money_rows=["Prior Revenue", "Revenue", "EBIT", "NOPAT"],
                pct_rows=["Revenue Growth", "EBIT Margin", "Tax Rate"],
            )

        with build_tab2:
            ppe_cols = ["Beginning PP&E", "CapEx % Sales", "CapEx", "D&A % PP&E", "D&A", "Ending PP&E"]
            hist_ppe = historical_display[["Year", "Beginning PP&E", "CapEx % Sales", "CapEx", "D&A % PP&E", "D&A", "Ending PP&E"]].copy() if not historical_display.empty else pd.DataFrame(columns=["Year"] + ppe_cols)
            combined_ppe = combine_hist_and_proj(hist_ppe, projection, ppe_cols)
            ppe_formulas = {
                "Beginning PP&E": "Previous year's Ending PP&E.",
                "CapEx % Sales": "User-selected CapEx as % of Sales assumption.",
                "CapEx": "Revenue Ã— CapEx % Sales",
                "D&A % PP&E": "User-selected D&A as % of PP&E assumption.",
                "D&A": "Beginning PP&E Ã— D&A % PP&E",
                "Ending PP&E": "Beginning PP&E + CapEx - D&A",
            }
            render_schedule_table(
                combined_ppe,
                ppe_formulas,
                money_rows=["Beginning PP&E", "CapEx", "D&A", "Ending PP&E"],
                pct_rows=["CapEx % Sales", "D&A % PP&E"],
            )

        with build_tab3:
            nwc_cols = ["Prior Revenue", "Revenue", "Prior NWC", "NWC % Sales", "NWC", "Change in NWC"]
            hist_nwc = historical_display[["Year", "Prior Revenue", "Revenue", "Prior NWC", "NWC % Sales", "NWC", "Change in NWC"]].copy() if not historical_display.empty else pd.DataFrame(columns=["Year"] + nwc_cols)
            combined_nwc = combine_hist_and_proj(hist_nwc, projection, nwc_cols)
            nwc_formulas = {
                "Prior Revenue": "Previous year's revenue.",
                "Revenue": "Prior Revenue Ã— (1 + Revenue Growth)",
                "Prior NWC": "Previous year's NWC.",
                "NWC % Sales": "User-selected NWC as % of Sales assumption.",
                "NWC": "Revenue Ã— NWC % Sales",
                "Change in NWC": "Current NWC - Prior NWC",
            }
            render_schedule_table(
                combined_nwc,
                nwc_formulas,
                money_rows=["Prior Revenue", "Revenue", "Prior NWC", "NWC", "Change in NWC"],
                pct_rows=["NWC % Sales"],
            )

        with build_tab4:
            fcf_cols = ["NOPAT", "D&A", "CapEx", "Change in NWC", "UFCF", "Discount Factor", "PV of UFCF"]
            hist_fcf = historical_display[["Year", "NOPAT", "D&A", "CapEx", "Change in NWC", "UFCF", "Discount Factor", "PV of UFCF"]].copy() if not historical_display.empty else pd.DataFrame(columns=["Year"] + fcf_cols)
            combined_fcf = combine_hist_and_proj(hist_fcf, projection, fcf_cols)
            fcf_formulas = {
                "NOPAT": "EBIT Ã— (1 - Tax Rate)",
                "D&A": "Beginning PP&E Ã— D&A % PP&E",
                "CapEx": "Revenue Ã— CapEx % Sales",
                "Change in NWC": "Current NWC - Prior NWC",
                "UFCF": "NOPAT + D&A - CapEx - Change in NWC",
                "Discount Factor": "1 / (1 + WACC)^t",
                "PV of UFCF": "UFCF Ã— Discount Factor",
            }
            render_schedule_table(
                combined_fcf,
                fcf_formulas,
                money_rows=["NOPAT", "D&A", "CapEx", "Change in NWC", "UFCF", "PV of UFCF"],
                decimal_rows=["Discount Factor"],
            )

        with build_tab5:
            ev_build = results["ev_bridge"].copy()
            ev_build_display = ev_build.copy()
            ev_build_display["Value"] = ev_build_display.apply(lambda row: f"{row['Value']:,.1f}" if row["Step"] == "Shares Outstanding (mm)" else (f"${row['Value']:,.2f}" if row["Step"] == "Intrinsic Value / Share" else f"${row['Value']:,.1f}"), axis=1)
            st.dataframe(ev_build_display, use_container_width=True, hide_index=True)
            terminal_df = pd.DataFrame(
                {
                    "Item": ["Final-Year UFCF", "Terminal Growth", "Terminal UFCF", "WACC", "Terminal Value", "PV of Terminal Value"],
                    "Value": [fmt_mm(projection.iloc[-1]["UFCF"]), fmt_pct(terminal_growth), fmt_mm(results["terminal_ufcf"]), fmt_pct(wacc), fmt_mm(results["terminal_value"]), fmt_mm(results["pv_terminal_value"])],
                    "Formula": ["From final forecast year", "Input", "Final-Year UFCF Ã— (1 + Terminal Growth)", "From CAPM/WACC inputs", "Terminal UFCF / (WACC - Terminal Growth)", "Terminal Value / (1 + WACC)^n"],
                }
            )
            st.dataframe(terminal_df, use_container_width=True, hide_index=True)

    with tab_charts:
        combined_rev_ebit = combine_hist_and_proj(historical_display, projection, ["Revenue", "EBIT"])
        make_chart(combined_rev_ebit, ["Revenue", "EBIT"], "Revenue and EBIT ($mm)")
        combined_ppe_nwc = combine_hist_and_proj(historical_display, projection, ["Ending PP&E", "NWC"])
        make_chart(combined_ppe_nwc, ["Ending PP&E", "NWC"], "PP&E and Net Working Capital ($mm)")
        combined_fcf = combine_hist_and_proj(historical_display, projection, ["UFCF", "PV of UFCF"])
        make_chart(combined_fcf, ["UFCF", "PV of UFCF"], "Unlevered Free Cash Flow ($mm)")

    with tab_assumptions:
        st.subheader("Selected Inputs vs. 3-Year Averages")
        if company_data:
            st.dataframe(build_input_benchmark_table(company_data, selected_inputs), use_container_width=True, hide_index=True)

        st.subheader("Historical Assumption Rates")
        if not historical_display.empty:
            hist_rates = historical_display[["Year", "Revenue Growth", "EBIT Margin", "Tax Rate", "CapEx % Sales", "D&A % PP&E", "NWC % Sales", "Pre-Tax Cost of Debt", "Debt % Capital"]].copy()
            hist_rates = format_display_df(hist_rates, pct_cols=["Revenue Growth", "EBIT Margin", "Tax Rate", "CapEx % Sales", "D&A % PP&E", "NWC % Sales", "Pre-Tax Cost of Debt", "Debt % Capital"])
            st.dataframe(hist_rates, use_container_width=True, hide_index=True)
        else:
            st.write("Historical rate benchmarks were not available for this ticker.")

        st.subheader("Calculation Guide")
        st.dataframe(build_formula_guide(), use_container_width=True, hide_index=True)

except Exception as e:
    st.error(f"Model error: {e}")
