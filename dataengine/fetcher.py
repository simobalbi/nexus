# ============================================================
#  NEXUS — Data Engine: Fetcher
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yfinance as yf
import pandas as pd
import numpy as np
import json
import time
from datetime import datetime, timedelta
from config.settings import CACHE_DIR, CACHE_EXPIRY_HOURS

# ── Cache ──────────────────────────────────────────────────

def _cache_path(ticker, data_type):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{ticker}_{data_type}.json")

def _is_cache_valid(path):
    if not os.path.exists(path):
        return False
    mtime = datetime.fromtimestamp(os.path.getmtime(path))
    return datetime.now() - mtime < timedelta(hours=CACHE_EXPIRY_HOURS)

def _save_cache(path, data):
    with open(path, "w") as f:
        json.dump(data, f, default=str)

def _load_cache(path):
    with open(path, "r") as f:
        return json.load(f)

# ── Fetch principale ───────────────────────────────────────

def fetch_all(ticker, force_refresh=False):
    cache_path = _cache_path(ticker, "all")
    if not force_refresh and _is_cache_valid(cache_path):
        try:
            cached = _load_cache(cache_path)
            if cached.get("info") and cached.get("prices"):
                print(f"[CACHE] {ticker}")
                return cached
        except Exception:
            pass
        try:
            os.remove(cache_path)          # cache vuota o corrotta: la scartiamo
        except Exception:
            pass

    print(f"[FETCH] {ticker}...")
    t = yf.Ticker(ticker)
    data = {}
    data["info"]       = _fetch_info(t)
    data["prices"]     = _fetch_prices(t)
    data["financials"] = _fetch_financials(t)
    data["metrics"]    = _compute_metrics(data)
    data["analyst"]    = _fetch_analyst(t)
    data["insider"]    = _fetch_insider(t)
    if data["info"] and data["prices"]:
        _save_cache(cache_path, data)      # salva solo download riusciti
        print(f"[OK] {ticker}")
    else:
        print(f"[WARN] {ticker}: dati incompleti, non salvati in cache")
    return data

# ── Info ───────────────────────────────────────────────────

def _norm_div_yield(i):
    """Le versioni recenti di yfinance danno dividendYield già in percentuale (0.45 = 0,45%).
    Lo riportiamo sempre in decimale confrontandolo con dividendo annuo / prezzo."""
    dy = i.get("dividendYield")
    rate = i.get("dividendRate") or i.get("trailingAnnualDividendRate")
    px = i.get("currentPrice") or i.get("regularMarketPrice") or i.get("previousClose")
    implied = (rate / px) if rate and px else i.get("trailingAnnualDividendYield")
    if dy is None:
        return implied
    try:
        dy = float(dy)
    except Exception:
        return implied
    if implied:
        return dy / 100 if abs(dy / 100 - implied) < abs(dy - implied) else dy
    return dy / 100 if dy > 0.2 else dy


def _fetch_info(t):
    try:
        i = t.info or {}
        if not (i.get("currentPrice") or i.get("regularMarketPrice") or i.get("longName") or i.get("shortName")):
            return {}
        return {
            "ticker":            i.get("symbol", "N/A"),
            "name":              i.get("longName") or i.get("shortName") or "N/A",
            "quote_type":        i.get("quoteType", "EQUITY"),
            "financial_currency":i.get("financialCurrency") or i.get("currency", "USD"),
            "sector":            i.get("sector", "N/A"),
            "industry":          i.get("industry", "N/A"),
            "country":           i.get("country", "N/A"),
            "currency":          i.get("currency", "USD"),
            "exchange":          i.get("exchange", "N/A"),
            "website":           i.get("website", "N/A"),
            "description":       i.get("longBusinessSummary", "N/A"),
            "employees":         i.get("fullTimeEmployees"),
            "current_price":     i.get("currentPrice") or i.get("regularMarketPrice"),
            "previous_close":    i.get("previousClose"),
            "week52_high":       i.get("fiftyTwoWeekHigh"),
            "week52_low":        i.get("fiftyTwoWeekLow"),
            "avg_volume":        i.get("averageVolume"),
            "market_cap":        i.get("marketCap"),
            "enterprise_value":  i.get("enterpriseValue"),
            "shares_outstanding":i.get("sharesOutstanding"),
            "float_shares":      i.get("floatShares"),
            "beta":              i.get("beta"),
            "pe_trailing":       i.get("trailingPE"),
            "pe_forward":        i.get("forwardPE"),
            "peg_ratio":         i.get("pegRatio"),
            "price_to_sales":    i.get("priceToSalesTrailing12Months"),
            "price_to_book":     i.get("priceToBook"),
            "ev_revenue":        i.get("enterpriseToRevenue"),
            "ev_ebitda":         i.get("enterpriseToEbitda"),
            "profit_margin":     i.get("profitMargins"),
            "operating_margin":  i.get("operatingMargins"),
            "gross_margin":      i.get("grossMargins"),
            "ebitda_margin":     i.get("ebitdaMargins"),
            "return_on_equity":  i.get("returnOnEquity"),
            "return_on_assets":  i.get("returnOnAssets"),
            "revenue_growth":    i.get("revenueGrowth"),
            "earnings_growth":   i.get("earningsGrowth"),
            "revenue_ttm":       i.get("totalRevenue"),
            "ebitda":            i.get("ebitda"),
            "net_income":        i.get("netIncomeToCommon"),
            "earnings_per_share":i.get("trailingEps"),
            "forward_eps":       i.get("forwardEps"),
            "total_cash":        i.get("totalCash"),
            "total_debt":        i.get("totalDebt"),
            "free_cashflow":     i.get("freeCashflow"),
            "operating_cashflow":i.get("operatingCashflow"),
            "dividend_yield":    _norm_div_yield(i),
            "dividend_rate":     i.get("dividendRate"),
            "payout_ratio":      i.get("payoutRatio"),
            "target_mean_price": i.get("targetMeanPrice"),
            "target_high_price": i.get("targetHighPrice"),
            "target_low_price":  i.get("targetLowPrice"),
            "recommendation":    i.get("recommendationKey"),
            "number_of_analysts":i.get("numberOfAnalystOpinions"),
        }
    except Exception as e:
        print(f"[ERROR] info: {e}")
        return {}

# ── Prezzi ─────────────────────────────────────────────────

def _fetch_prices(t):
    try:
        hist   = t.history(period="5y", interval="1d")
        hist1y = t.history(period="1y", interval="1d")
        if hist.empty:
            return {}

        closes   = hist["Close"].dropna()
        closes1y = hist1y["Close"].dropna()
        current  = float(closes.iloc[-1])

        def ret(past_price):
            return round((current - past_price) / past_price * 100, 2) if past_price else None

        p1w  = float(closes.iloc[-6])   if len(closes) > 6   else None
        p1m  = float(closes.iloc[-22])  if len(closes) > 22  else None
        p3m  = float(closes.iloc[-66])  if len(closes) > 66  else None
        p6m  = float(closes.iloc[-132]) if len(closes) > 132 else None
        p12m = float(closes.iloc[-252]) if len(closes) > 252 else None

        daily_ret = closes1y.pct_change().dropna()

        vol_30d  = float(daily_ret.tail(30).std()  * np.sqrt(252) * 100) if len(daily_ret) >= 30  else None
        vol_60d  = float(daily_ret.tail(60).std()  * np.sqrt(252) * 100) if len(daily_ret) >= 60  else None
        vol_90d  = float(daily_ret.tail(90).std()  * np.sqrt(252) * 100) if len(daily_ret) >= 90  else None
        vol_252d = float(daily_ret.std()            * np.sqrt(252) * 100) if len(daily_ret) >= 100 else None

        rolling_max = closes1y.cummax()
        drawdown    = (closes1y - rolling_max) / rolling_max
        max_dd_1y   = float(drawdown.min() * 100)

        rf_daily  = 0.045 / 252
        excess    = daily_ret - rf_daily
        sharpe_1y = float(excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else None
        down      = excess[excess < 0]
        sortino   = float(excess.mean() / down.std() * np.sqrt(252)) if len(down) > 0 else None

        year_start = closes[closes.index.year == datetime.now().year]
        ytd = ret(float(year_start.iloc[0])) if not year_start.empty else None
        mom_12_1 = ret(p12m) if p12m and p1m else None

        return {
            "current_price":   current,
            "return_1w":       ret(p1w),
            "return_1m":       ret(p1m),
            "return_3m":       ret(p3m),
            "return_6m":       ret(p6m),
            "return_12m":      ret(p12m),
            "return_12_1m":    mom_12_1,
            "ytd_return":      ytd,
            "volatility_30d":  vol_30d,
            "volatility_60d":  vol_60d,
            "volatility_90d":  vol_90d,
            "volatility_252d": vol_252d,
            "max_drawdown_1y": max_dd_1y,
            "sharpe_1y":       sharpe_1y,
            "sortino_1y":      sortino,
            "dates":   [str(d.date()) for d in closes.index],
            "closes":  [round(float(v), 4) for v in closes.values],
            "volumes": [int(v) for v in hist["Volume"].values],
        }
    except Exception as e:
        print(f"[ERROR] prices: {e}")
        return {}

# ── Financials ─────────────────────────────────────────────

def _fetch_financials(t):
    try:
        result = {}
        inc = t.income_stmt
        bal = t.balance_sheet
        cf  = t.cashflow

        def get_row(df, name):
            try:
                if df is not None and not df.empty and name in df.index:
                    return [round(float(v), 2) if not np.isnan(v) else 0 for v in df.loc[name].values]
            except:
                pass
            return []

        if inc is not None and not inc.empty:
            result["revenue_annual"]             = get_row(inc, "Total Revenue")
            result["gross_profit_annual"]        = get_row(inc, "Gross Profit")
            result["operating_income_annual"]    = get_row(inc, "Operating Income")
            result["net_income_annual"]          = get_row(inc, "Net Income")
            result["ebitda_annual"]              = get_row(inc, "EBITDA")
            result["ebit_annual"]                = get_row(inc, "EBIT")
            result["interest_expense_annual"]    = get_row(inc, "Interest Expense")
            result["tax_provision_annual"]       = get_row(inc, "Tax Provision")
            result["pretax_income_annual"]       = get_row(inc, "Pretax Income")
            result["dates_annual"]               = [str(c.date()) for c in inc.columns]

        if bal is not None and not bal.empty:
            result["total_assets_annual"]        = get_row(bal, "Total Assets")
            result["total_equity_annual"]        = get_row(bal, "Stockholders Equity")
            result["total_debt_annual"]          = get_row(bal, "Total Debt")
            result["cash_annual"]                = get_row(bal, "Cash And Cash Equivalents")
            result["current_assets_annual"]      = get_row(bal, "Current Assets")
            result["current_liabilities_annual"] = get_row(bal, "Current Liabilities")
            result["inventory_annual"]           = get_row(bal, "Inventory")
            result["receivables_annual"]         = get_row(bal, "Receivables")
            result["invested_capital_annual"]    = get_row(bal, "Invested Capital")
            result["retained_earnings_annual"]   = get_row(bal, "Retained Earnings")
            result["total_liabilities_annual"]   = get_row(bal, "Total Liabilities Net Minority Interest")
            result["long_term_debt_annual"]      = get_row(bal, "Long Term Debt")
            result["shares_annual"]              = get_row(bal, "Ordinary Shares Number") or get_row(bal, "Share Issued")

        if cf is not None and not cf.empty:
            result["operating_cf_annual"]        = get_row(cf, "Operating Cash Flow")
            result["capex_annual"]               = get_row(cf, "Capital Expenditure")
            result["buybacks_annual"]            = get_row(cf, "Repurchase Of Capital Stock")
            result["dividends_paid_annual"]      = get_row(cf, "Payment Of Dividends")
            ocf   = np.array(get_row(cf, "Operating Cash Flow"))
            capex = np.array(get_row(cf, "Capital Expenditure"))
            if len(ocf) and len(capex):
                result["fcf_annual"] = [round(float(o + c), 2) for o, c in zip(ocf, capex)]

        # ── DATI TRIMESTRALI ESTESI (per grafico storico lungo) ──
        # Usa quarterly_financials che in alcune versioni ha più storia
        inc_q = t.quarterly_income_stmt
        try:
            inc_q2 = t.quarterly_financials
            if inc_q2 is not None and not inc_q2.empty:
                if inc_q is None or inc_q.empty or len(inc_q2.columns) > len(inc_q.columns):
                    inc_q = inc_q2
        except:
            pass

        if inc_q is not None and not inc_q.empty:
            result["revenue_quarterly"]          = get_row(inc_q, "Total Revenue")
            result["net_income_quarterly"]       = get_row(inc_q, "Net Income")
            result["gross_profit_quarterly"]     = get_row(inc_q, "Gross Profit")
            result["operating_income_quarterly"] = get_row(inc_q, "Operating Income")
            result["dates_quarterly"]            = [str(c.date()) for c in inc_q.columns]

        # ── SERIE TTM ESTESA per grafico valuation ──────────────
        # Costruisce EPS TTM e Revenue TTM rolling su tutti i trimestri disponibili
        try:
            if result.get("net_income_quarterly") and result.get("dates_quarterly"):
                ni_q  = result["net_income_quarterly"]
                dt_q  = result["dates_quarterly"]
                rv_q  = result.get("revenue_quarterly", [])
                gp_q  = result.get("gross_profit_quarterly", [])
                oi_q  = result.get("operating_income_quarterly", [])

                import pandas as pd_f
                # TTM = somma rolling 4 trimestri
                ni_series = pd_f.Series(ni_q, index=pd_f.to_datetime(dt_q)).sort_index()
                ni_ttm    = ni_series.rolling(4, min_periods=1).sum()
                result["ni_ttm_dates"]  = [str(d.date()) for d in ni_ttm.index]
                result["ni_ttm_values"] = [round(float(v), 2) for v in ni_ttm.values]

                if rv_q:
                    rv_series = pd_f.Series(rv_q, index=pd_f.to_datetime(dt_q)).sort_index()
                    rv_ttm    = rv_series.rolling(4, min_periods=1).sum()
                    result["rv_ttm_dates"]  = [str(d.date()) for d in rv_ttm.index]
                    result["rv_ttm_values"] = [round(float(v), 2) for v in rv_ttm.values]

                if gp_q:
                    gp_series = pd_f.Series(gp_q, index=pd_f.to_datetime(dt_q)).sort_index()
                    gp_ttm    = gp_series.rolling(4, min_periods=1).sum()
                    result["gp_ttm_dates"]  = [str(d.date()) for d in gp_ttm.index]
                    result["gp_ttm_values"] = [round(float(v), 2) for v in gp_ttm.values]

                if oi_q:
                    oi_series = pd_f.Series(oi_q, index=pd_f.to_datetime(dt_q)).sort_index()
                    oi_ttm    = oi_series.rolling(4, min_periods=1).sum()
                    result["oi_ttm_dates"]  = [str(d.date()) for d in oi_ttm.index]
                    result["oi_ttm_values"] = [round(float(v), 2) for v in oi_ttm.values]

                # EBITDA TTM (Operating Income + D&A approssimato)
                # Usiamo gross profit - operating income come proxy D&A
                if oi_q and gp_q:
                    try:
                        da_q = [g - o for g, o in zip(
                            result.get("gross_profit_quarterly", []),
                            result.get("operating_income_quarterly", [])
                        )]
                        ebitda_q_vals = [o + d for o, d in zip(oi_q, da_q)]
                        ebitda_q_s = pd_f.Series(ebitda_q_vals, index=pd_f.to_datetime(dt_q)).sort_index()
                        ebitda_ttm = ebitda_q_s.rolling(4, min_periods=1).sum()
                        result["ebitda_ttm_dates"]  = [str(d.date()) for d in ebitda_ttm.index]
                        result["ebitda_ttm_values"] = [round(float(v), 2) for v in ebitda_ttm.values]
                    except:
                        pass


        except Exception as e:
            print(f"[WARN] TTM calc: {e}")

        return result
    except Exception as e:
        print(f"[ERROR] financials: {e}")
        return {}

# ── Metriche calcolate ─────────────────────────────────────

def _compute_metrics(data):
    m    = {}
    info = data.get("info", {})
    fin  = data.get("financials", {})

    try:
        # ROIC = NOPAT / capitale investito (utile operativo dopo le tasse, non utile netto)
        ic = (fin.get("invested_capital_annual") or [None])[0]
        oi_ttm_l = fin.get("oi_ttm_values", [])
        ebit_r = (oi_ttm_l[-1] if oi_ttm_l else None) or (fin.get("operating_income_annual") or [None])[0]
        tax_l, pre_l = fin.get("tax_provision_annual", []), fin.get("pretax_income_annual", [])
        rates = [tx / pt for tx, pt in zip(tax_l, pre_l) if pt and pt > 0]
        tax_rate = min(max(float(np.median(rates)), 0.0), 0.35) if rates else 0.21
        if ic and ic > 0 and ebit_r:
            m["roic"] = round(ebit_r * (1 - tax_rate) / ic * 100, 2)

        m["roe"] = round((info.get("return_on_equity") or 0) * 100, 2)
        m["roa"] = round((info.get("return_on_assets") or 0) * 100, 2)

        debt = info.get("total_debt") or 0
        eq   = (fin.get("total_equity_annual") or [None])[0]
        if eq and eq != 0:
            m["debt_to_equity"] = round(debt / eq, 2)

        # Usa EBIT TTM se disponibile
        oi_ttm_v = fin.get("oi_ttm_values", [])
        ebit = (oi_ttm_v[-1] if oi_ttm_v else None) or (fin.get("ebit_annual") or [None])[0]
        interest = (fin.get("interest_expense_annual") or [None])[0]
        if ebit and interest and interest != 0:
            m["interest_coverage"] = round(abs(ebit / interest), 2)

        ca = (fin.get("current_assets_annual") or [None])[0]
        cl = (fin.get("current_liabilities_annual") or [None])[0]
        if ca and cl and cl != 0:
            m["current_ratio"] = round(ca / cl, 2)

        # ── MARGINI calcolati da dati TTM trimestrali (più affidabili di yfinance) ──
        rv_ttm_list = fin.get("rv_ttm_values", [])
        gp_ttm_list = fin.get("gp_ttm_values", [])
        oi_ttm_list = fin.get("oi_ttm_values", [])
        ni_ttm_list = fin.get("ni_ttm_values", [])
        rv_last = rv_ttm_list[-1] if rv_ttm_list else None

        def _ttm_margin(lst, fallback_key):
            if rv_last and lst and lst[-1] is not None:
                return round(lst[-1] / rv_last * 100, 2)
            v = info.get(fallback_key)
            return round(v * 100, 2) if v is not None else None

        gm_calc = _ttm_margin(gp_ttm_list, "gross_margin")
        om_calc = _ttm_margin(oi_ttm_list, "operating_margin")
        nm_calc = _ttm_margin(ni_ttm_list, "profit_margin")

        # Controllo di coerenza: il margine operativo non può superare il lordo
        if gm_calc is not None and om_calc is not None and om_calc > gm_calc:
            om_calc = None

        m["gross_margin"]     = gm_calc
        m["operating_margin"] = om_calc
        m["net_margin"]       = nm_calc
        m["ebitda_margin"]    = round((info.get("ebitda_margin") or 0) * 100, 2)

        # Usa FCF TTM dai dati trimestrali se disponibile (più aggiornato)
        fcf_ttm_v = fin.get("fcf_ttm_values", [])
        fcf = info.get("free_cashflow") or 0
        rev = info.get("revenue_ttm") or 0
        if rev != 0:
            m["fcf_margin"] = round(fcf / rev * 100, 2)

        mc = info.get("market_cap") or 0
        if fcf != 0 and mc != 0:
            m["p_fcf"] = round(mc / fcf, 2)

        pe = info.get("pe_trailing")
        if pe and pe != 0:
            m["earnings_yield"] = round(100 / pe, 2)

        if mc and mc != 0 and fcf:
            m["fcf_yield"] = round(fcf / mc * 100, 2)

        cash = info.get("total_cash") or 0
        m["net_debt"] = round((debt - cash) / 1e9, 2)
        ebitda = info.get("ebitda") or 0
        if ebitda != 0:
            m["net_debt_ebitda"] = round((debt - cash) / ebitda, 2)

        assets = (fin.get("total_assets_annual") or [None])[0]
        if assets and assets != 0 and rev != 0:
            m["asset_turnover"] = round(rev / assets, 2)

        div_yield = (info.get("dividend_yield") or 0) * 100
        buybacks  = (fin.get("buybacks_annual") or [None])[0] or 0
        if mc and mc != 0:
            m["shareholder_yield"] = round(div_yield + abs(buybacks) / mc * 100, 2)

        eps    = info.get("earnings_per_share") or 0
        shares = info.get("shares_outstanding") or 1
        eq_list= fin.get("total_equity_annual", [])
        bvps   = eq_list[0] / shares if eq_list else 0
        if eps > 0 and bvps > 0:
            m["graham_number"] = round((22.5 * eps * bvps) ** 0.5, 2)

        price  = info.get("current_price") or 0
        target = info.get("target_mean_price") or 0
        if price and target:
            m["analyst_upside"] = round((target - price) / price * 100, 2)

        rev_list = fin.get("revenue_annual", [])
        if len(rev_list) >= 4 and rev_list[3] and rev_list[3] != 0:
            m["revenue_cagr_3y"] = round(((rev_list[0] / rev_list[3]) ** (1/3) - 1) * 100, 2)
        if len(rev_list) >= 6 and rev_list[5] and rev_list[5] != 0:
            m["revenue_cagr_5y"] = round(((rev_list[0] / rev_list[5]) ** (1/5) - 1) * 100, 2)

        rev_growth_pct = (info.get("revenue_growth") or 0) * 100
        m["rule_of_40"] = round(rev_growth_pct + m.get("fcf_margin", 0), 2)
        m["altman_z"]   = _altman_z(info, fin)
        m["piotroski_f"]= _piotroski(info, fin)

    except Exception as e:
        print(f"[ERROR] metrics: {e}")

    return m

def _altman_z(info, fin):
    """Altman Z-score (versione originale per aziende quotate):
    1,2·CCN/TA + 1,4·Utili non distribuiti/TA + 3,3·EBIT/TA + 0,6·Capitalizzazione/Passività totali + 1,0·Ricavi/TA"""
    try:
        f0 = lambda k: (fin.get(k) or [None])[0]
        ca, cl, ta = f0("current_assets_annual"), f0("current_liabilities_annual"), f0("total_assets_annual")
        re_, tl = f0("retained_earnings_annual"), f0("total_liabilities_annual")
        ebit = f0("operating_income_annual") or f0("ebit_annual")
        rev, mc = info.get("revenue_ttm"), info.get("market_cap")
        if not ta or ta <= 0 or None in (ca, cl, re_, ebit) or not rev or not mc or not tl:
            return None
        x1 = (ca - cl) / ta
        x2 = re_ / ta
        x3 = ebit / ta
        x4 = mc / tl
        x5 = rev / ta
        return round(1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5, 2)
    except Exception:
        return None

def _piotroski(info, fin):
    """Piotroski F-score (0-9), confronto ultimo esercizio vs precedente.
    Redditività: ROA>0, CFO>0, ΔROA>0, CFO>Utile. Leva/liquidità: Δdebito LT/attivo<0, Δcurrent ratio>0,
    nessuna nuova emissione di azioni. Efficienza: Δmargine lordo>0, Δrotazione dell'attivo>0.
    Un criterio senza dati non dà punti."""
    def two(k):
        v = fin.get(k) or []
        return (v[0], v[1]) if len(v) >= 2 and v[0] not in (None, 0) and v[1] not in (None, 0) else (None, None)
    score = 0
    try:
        ni0, ni1 = two("net_income_annual")
        ta0, ta1 = two("total_assets_annual")
        cfo = (fin.get("operating_cf_annual") or [None])[0]
        ni_now = (fin.get("net_income_annual") or [None])[0]
        ta_now = (fin.get("total_assets_annual") or [None])[0]
        # 1-4 redditività
        if ni_now is not None and ta_now and ni_now / ta_now > 0: score += 1
        if cfo is not None and cfo > 0: score += 1
        if None not in (ni0, ni1, ta0, ta1) and ni0 / ta0 > ni1 / ta1: score += 1
        if cfo is not None and ni_now is not None and cfo > ni_now: score += 1
        # 5-7 leva, liquidità, diluizione
        ltd = fin.get("long_term_debt_annual") or []
        if len(ltd) >= 2 and None not in (ta0, ta1) and ltd[0] / ta0 < ltd[1] / ta1: score += 1
        ca0, ca1 = two("current_assets_annual")
        cl0, cl1 = two("current_liabilities_annual")
        if None not in (ca0, ca1, cl0, cl1) and ca0 / cl0 > ca1 / cl1: score += 1
        sh0, sh1 = two("shares_annual")
        if None not in (sh0, sh1) and sh0 <= sh1: score += 1
        # 8-9 efficienza
        gp0, gp1 = two("gross_profit_annual")
        rv0, rv1 = two("revenue_annual")
        if None not in (gp0, gp1, rv0, rv1) and gp0 / rv0 > gp1 / rv1: score += 1
        if None not in (rv0, rv1, ta0, ta1) and rv0 / ta0 > rv1 / ta1: score += 1
    except Exception:
        pass
    return score

def _fetch_analyst(t):
    try:
        eh = t.earnings_history
        if eh is not None and not eh.empty:
            records = eh[["epsEstimate","epsActual","surprisePercent"]].tail(8).to_dict("records")
            return {"earnings_surprise": records}
        return {}
    except:
        return {}

def _fetch_insider(t):
    try:
        ins = t.insider_transactions
        if ins is not None and not ins.empty:
            cols = [c for c in ["Shares","Value","Text","Transaction","Insider","Position"] if c in ins.columns]
            return {"transactions": ins[cols].head(20).to_dict("records")}
        return {}
    except:
        return {}

def fetch_universe(tickers, delay=0.5):
    universe = {}
    for i, ticker in enumerate(tickers):
        print(f"[{i+1}/{len(tickers)}] {ticker}...")
        try:
            universe[ticker] = fetch_all(ticker)
            time.sleep(delay)
        except Exception as e:
            print(f"[ERROR] {ticker}: {e}")
            universe[ticker] = {}
    return universe