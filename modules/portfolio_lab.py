# ============================================================
#  NEXUS — Portfolio Lab
#  Markowitz, Monte Carlo, VaR/CVaR, Risk Decomposition
# ============================================================

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize


def fetch_returns(tickers: list, period: str = "3y") -> pd.DataFrame:
    data = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(name=tickers[0])
    returns = data.pct_change().dropna()
    return returns


def markowitz_optimize(returns: pd.DataFrame, mode: str = "max_sharpe", rf: float = 0.045) -> dict:
    tickers = list(returns.columns)
    n  = len(tickers)
    mu  = returns.mean() * 252
    cov = returns.cov()  * 252
    cov_np = cov.values

    if mode == "equal_weight":
        weights = np.array([1/n] * n)
        return _portfolio_stats(weights, mu.values, cov_np, tickers, rf)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.0, 0.40)] * n
    w0 = np.array([1/n] * n)

    if mode == "max_sharpe":
        def neg_sharpe(w):
            ret = np.dot(w, mu.values)
            vol = np.sqrt(w @ cov_np @ w)
            return -(ret - rf) / vol if vol > 0 else 0
        result = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=constraints)

    elif mode == "min_vol":
        def portfolio_vol(w):
            return np.sqrt(w @ cov_np @ w)
        result = minimize(portfolio_vol, w0, method="SLSQP", bounds=bounds, constraints=constraints)

    elif mode == "max_return":
        def neg_return(w):
            return -np.dot(w, mu.values)
        result = minimize(neg_return, w0, method="SLSQP", bounds=bounds, constraints=constraints)

    else:
        return _portfolio_stats(w0, mu.values, cov_np, tickers, rf)

    weights = np.clip(result.x, 0, 1)
    weights /= weights.sum()
    return _portfolio_stats(weights, mu.values, cov_np, tickers, rf)


def _portfolio_stats(weights, mu, cov, tickers, rf=0.045):
    ret = np.dot(weights, mu)
    vol = np.sqrt(weights @ cov @ weights)
    sharpe = (ret - rf) / vol if vol > 0 else 0

    marginal_risk   = cov @ weights
    risk_contrib    = weights * marginal_risk / vol if vol > 0 else weights * 0
    risk_contrib_pct = risk_contrib / risk_contrib.sum() * 100

    return {
        "weights":          {t: round(float(w) * 100, 2) for t, w in zip(tickers, weights)},
        "expected_return":  round(ret * 100, 2),
        "volatility":       round(vol * 100, 2),
        "sharpe_ratio":     round(sharpe, 3),
        "risk_contribution":{t: round(float(r), 2) for t, r in zip(tickers, risk_contrib_pct)},
    }


def efficient_frontier(returns: pd.DataFrame, n_points: int = 40, rf: float = 0.045) -> dict:
    tickers = list(returns.columns)
    n   = len(tickers)
    mu  = returns.mean().values * 252
    cov = returns.cov().values  * 252

    target_returns = np.linspace(mu.min(), mu.max(), n_points)
    frontier_vols, frontier_rets, frontier_sharpes = [], [], []

    for target in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, t=target: np.dot(w, mu) - t}
        ]
        bounds = [(0.0, 0.40)] * n
        w0 = np.array([1/n] * n)
        try:
            result = minimize(
                lambda w: np.sqrt(w @ cov @ w),
                w0, method="SLSQP", bounds=bounds, constraints=constraints
            )
            if result.success:
                vol    = np.sqrt(result.x @ cov @ result.x)
                sharpe = (target - rf) / vol if vol > 0 else 0
                frontier_vols.append(round(vol * 100, 3))
                frontier_rets.append(round(target * 100, 3))
                frontier_sharpes.append(round(sharpe, 3))
        except:
            pass

    return {
        "volatilities": frontier_vols,
        "returns":      frontier_rets,
        "sharpes":      frontier_sharpes,
    }


def monte_carlo(returns: pd.DataFrame, weights: dict,
                initial_value: float = 10000,
                n_simulations: int = 5000,
                horizon_days: int = 252) -> dict:

    available = [t for t in weights if t in returns.columns]
    if not available:
        return {"error": "Nessun ticker disponibile"}

    w = np.array([weights[t] / 100 for t in available])
    w /= w.sum()

    ret_av  = returns[available]
    mu_d    = ret_av.mean().values
    cov_d   = ret_av.cov().values

    port_values = np.zeros((n_simulations, horizon_days + 1))
    port_values[:, 0] = initial_value

    for sim in range(n_simulations):
        daily = np.random.multivariate_normal(mu_d, cov_d, horizon_days)
        port_daily = daily @ w
        port_values[sim, 1:] = initial_value * np.cumprod(1 + port_daily)

    final = port_values[:, -1]

    pcts = {
        "p5":  round(np.percentile(final, 5), 2),
        "p10": round(np.percentile(final, 10), 2),
        "p25": round(np.percentile(final, 25), 2),
        "p50": round(np.percentile(final, 50), 2),
        "p75": round(np.percentile(final, 75), 2),
        "p90": round(np.percentile(final, 90), 2),
        "p95": round(np.percentile(final, 95), 2),
    }

    indices = {
        "bear": np.argmin(np.abs(final - pcts["p10"])),
        "base": np.argmin(np.abs(final - pcts["p50"])),
        "bull": np.argmin(np.abs(final - pcts["p90"])),
    }
    fan_chart = {
        s: [round(v, 2) for v in port_values[idx, :]]
        for s, idx in indices.items()
    }

    return {
        "initial_value":   initial_value,
        "horizon_days":    horizon_days,
        "n_simulations":   n_simulations,
        "percentiles":     pcts,
        "fan_chart":       fan_chart,
        "prob_profit":     round((final > initial_value).mean() * 100, 1),
        "prob_loss_10pct": round((final < initial_value * 0.9).mean() * 100, 1),
        "prob_gain_20pct": round((final > initial_value * 1.2).mean() * 100, 1),
        "expected_final":  round(float(final.mean()), 2),
    }


def compute_var_cvar(returns: pd.DataFrame, weights: dict,
                     portfolio_value: float = 10000) -> dict:

    available = [t for t in weights if t in returns.columns]
    if not available:
        return {}

    w = np.array([weights[t] / 100 for t in available])
    w /= w.sum()
    port_ret = returns[available] @ w

    results = {}
    for conf in [0.95, 0.99]:
        var_1d  = np.percentile(port_ret, (1 - conf) * 100)
        cvar_1d = port_ret[port_ret <= var_1d].mean()
        var_1m  = var_1d  * np.sqrt(21)
        cvar_1m = cvar_1d * np.sqrt(21)
        label   = f"conf_{int(conf*100)}"
        results[label] = {
            "var_1d_pct":   round(var_1d  * 100, 3),
            "var_1d_abs":   round(var_1d  * portfolio_value, 2),
            "cvar_1d_pct":  round(cvar_1d * 100, 3),
            "cvar_1d_abs":  round(cvar_1d * portfolio_value, 2),
            "var_1m_pct":   round(var_1m  * 100, 3),
            "var_1m_abs":   round(var_1m  * portfolio_value, 2),
            "cvar_1m_pct":  round(cvar_1m * 100, 3),
            "cvar_1m_abs":  round(cvar_1m * portfolio_value, 2),
        }

    # Statistiche portafoglio
    ann_ret = port_ret.mean() * 252
    ann_vol = port_ret.std()  * np.sqrt(252)
    rf      = 0.045
    sharpe  = (ann_ret - rf) / ann_vol if ann_vol > 0 else None
    down    = port_ret[port_ret < 0]
    sortino = (ann_ret - rf) / (down.std() * np.sqrt(252)) if len(down) > 0 else None

    cum     = (1 + port_ret).cumprod()
    roll_max= cum.cummax()
    max_dd  = float(((cum - roll_max) / roll_max).min() * 100)

    # Beta vs SPY
    try:
        spy = yf.download("SPY", period="3y", auto_adjust=True, progress=False)["Close"].pct_change().dropna()
        common = port_ret.index.intersection(spy.index)
        if len(common) > 50:
            p = port_ret.loc[common].values
            s = spy.loc[common].values
            beta     = np.cov(p, s)[0, 1] / np.var(s)
            corr_spy = np.corrcoef(p, s)[0, 1]
            calmar   = ann_ret / abs(max_dd / 100) if max_dd != 0 else None
        else:
            beta = corr_spy = calmar = None
    except:
        beta = corr_spy = calmar = None

    results["portfolio_stats"] = {
        "ann_return_pct":   round(ann_ret * 100, 2),
        "ann_vol_pct":      round(ann_vol * 100, 2),
        "sharpe":           round(sharpe, 3)  if sharpe  else None,
        "sortino":          round(sortino, 3) if sortino else None,
        "calmar":           round(calmar, 3)  if calmar  else None,
        "max_drawdown_pct": round(max_dd, 2),
        "beta_spy":         round(beta, 3)     if beta     else None,
        "corr_spy":         round(corr_spy, 3) if corr_spy else None,
    }

    return results


def correlation_matrix(returns: pd.DataFrame, tickers: list) -> dict:
    available = [t for t in tickers if t in returns.columns]
    corr = returns[available].corr()
    return {
        "tickers": available,
        "matrix":  [[round(v, 3) for v in row] for row in corr.values],
    }