# ============================================================
#  NEXUS — Fundamental Analyzer + DCF
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import DCF


def run_dcf(data: dict) -> dict:
    info    = data.get("info", {})
    fin     = data.get("financials", {})

    sector = info.get("sector", "default")
    wacc   = DCF["wacc_by_sector"].get(sector, DCF["wacc_by_sector"]["default"])
    years  = DCF["years_projection"]
    tgr    = DCF["terminal_growth_rate"]
    mos    = DCF["margin_of_safety"]

    fcf_base = info.get("free_cashflow") or 0
    fcf_list = fin.get("fcf_annual", [])
    if fcf_list and fcf_list[0]:
        fcf_base = fcf_list[0]

    if fcf_base <= 0:
        return {"error": "FCF negativo o non disponibile — DCF non calcolabile"}

    rev_growth  = (info.get("revenue_growth") or 0)
    earn_growth = (info.get("earnings_growth") or 0)
    base_growth = max(min((rev_growth + earn_growth) / 2, 0.35), -0.05)

    shares = info.get("shares_outstanding") or 1
    price  = info.get("current_price") or 0
    cash   = info.get("total_cash") or 0
    debt   = info.get("total_debt") or 0

    scenarios = {
        "base": {"growth": base_growth,        "wacc": wacc},
        "bull": {"growth": base_growth + 0.05, "wacc": wacc - 0.01},
        "bear": {"growth": max(base_growth - 0.05, -0.02), "wacc": wacc + 0.015},
    }

    results = {}
    for name, params in scenarios.items():
        fv     = _dcf_calc(fcf_base, params["growth"], params["wacc"], tgr, years, cash, debt, shares)
        upside = round((fv - price) / price * 100, 1) if price else None
        results[name] = {
            "fair_value":  round(fv, 2),
            "upside_pct":  upside,
            "growth_rate": round(params["growth"] * 100, 1),
            "wacc":        round(params["wacc"] * 100, 1),
            "mos_price":   round(fv * (1 - mos), 2),
        }

    # Sensitivity table
    wacc_range   = [wacc - 0.02, wacc - 0.01, wacc, wacc + 0.01, wacc + 0.02]
    growth_range = [
        base_growth - 0.05, base_growth - 0.025,
        base_growth,
        base_growth + 0.025, base_growth + 0.05
    ]

    sensitivity = []
    for g in growth_range:
        row = {"growth_rate": f"{round(g*100,1)}%"}
        for w in wacc_range:
            fv     = _dcf_calc(fcf_base, g, w, tgr, years, cash, debt, shares)
            upside = round((fv - price) / price * 100, 1) if price else 0
            row[f"{round(w*100,1)}%"] = upside
        sensitivity.append(row)

    return {
        "scenarios":   results,
        "sensitivity": sensitivity,
        "inputs": {
            "fcf_base":         round(fcf_base / 1e9, 3),
            "base_growth_rate": round(base_growth * 100, 1),
            "wacc":             round(wacc * 100, 1),
            "terminal_growth":  round(tgr * 100, 1),
            "years":            years,
            "margin_of_safety": round(mos * 100, 1),
        }
    }


def _dcf_calc(fcf_base, growth_rate, wacc, terminal_growth, years, cash, debt, shares):
    try:
        pv_fcfs = 0
        fcf = fcf_base
        stage1 = growth_rate
        stage2 = growth_rate * 0.6

        for year in range(1, years + 1):
            g   = stage1 if year <= 5 else stage2
            fcf = fcf * (1 + g)
            pv_fcfs += fcf / (1 + wacc) ** year

        terminal_fcf   = fcf * (1 + terminal_growth)
        terminal_value = terminal_fcf / (wacc - terminal_growth)
        pv_terminal    = terminal_value / (1 + wacc) ** years

        equity_value = pv_fcfs + pv_terminal + cash - debt
        return max(equity_value / shares, 0)
    except:
        return 0


def compute_red_green_flags(data: dict) -> dict:
    info    = data.get("info", {})
    metrics = data.get("metrics", {})
    fin     = data.get("financials", {})

    red_flags   = []
    green_flags = []

    # FCF vs Net Income
    fcf = info.get("free_cashflow") or 0
    ni  = info.get("net_income") or 0
    if ni > 0 and fcf < ni * 0.5:
        red_flags.append({
            "flag":     "FCF molto inferiore al Net Income",
            "detail":   f"FCF: ${round(fcf/1e9,2)}B vs Net Income: ${round(ni/1e9,2)}B. Possibile bassa qualità degli utili.",
            "severity": "alta"
        })
    elif fcf > ni * 1.2 and ni > 0:
        green_flags.append({
            "flag":     "FCF superiore al Net Income",
            "detail":   "L'azienda converte gli utili in cassa meglio di quanto mostri il conto economico.",
            "severity": "positiva"
        })

    # Altman Z-Score
    z = metrics.get("altman_z")
    if z is not None:
        if z < 1.8:
            red_flags.append({
                "flag":     f"Altman Z-Score in zona distress ({z})",
                "detail":   "Sotto 1.8 indica alto rischio di difficoltà finanziaria.",
                "severity": "alta"
            })
        elif z > 3.0:
            green_flags.append({
                "flag":     f"Altman Z-Score solido ({z})",
                "detail":   "Sopra 3.0 indica basso rischio di default.",
                "severity": "positiva"
            })

    # Piotroski F-Score
    pf = metrics.get("piotroski_f")
    if pf is not None:
        if pf >= 7:
            green_flags.append({
                "flag":     f"Piotroski F-Score alto ({pf}/9)",
                "detail":   "Score ≥ 7 indica azienda finanziariamente solida su 9 criteri oggettivi.",
                "severity": "positiva"
            })
        elif pf <= 3:
            red_flags.append({
                "flag":     f"Piotroski F-Score basso ({pf}/9)",
                "detail":   "Score ≤ 3 indica debolezza su multipli criteri di salute finanziaria.",
                "severity": "media"
            })

    # Margini in contrazione
    gp  = fin.get("gross_profit_annual", [])
    rv  = fin.get("revenue_annual", [])
    if len(gp) >= 3 and len(rv) >= 3:
        margins = [g/r for g, r in zip(gp[:3], rv[:3]) if r != 0]
        if len(margins) == 3 and margins[0] < margins[1] < margins[2]:
            red_flags.append({
                "flag":     "Gross Margin in contrazione (3 anni)",
                "detail":   f"{round(margins[2]*100,1)}% → {round(margins[1]*100,1)}% → {round(margins[0]*100,1)}%. Possibile erosione del pricing power.",
                "severity": "media"
            })
        elif len(margins) == 3 and margins[0] > margins[1] > margins[2]:
            green_flags.append({
                "flag":     "Gross Margin in espansione (3 anni)",
                "detail":   f"{round(margins[2]*100,1)}% → {round(margins[1]*100,1)}% → {round(margins[0]*100,1)}%.",
                "severity": "positiva"
            })

    # Debito crescente con EBITDA stabile
    debt_list   = fin.get("total_debt_annual", [])
    ebitda_list = fin.get("ebitda_annual", [])
    if len(debt_list) >= 2 and len(ebitda_list) >= 2 and ebitda_list[1]:
        if debt_list[0] > debt_list[1] * 1.2 and abs(ebitda_list[0] - ebitda_list[1]) / abs(ebitda_list[1]) < 0.05:
            red_flags.append({
                "flag":     "Debito in forte crescita con EBITDA stabile",
                "detail":   "Il debito cresce >20% senza corrispondente crescita dell'EBITDA.",
                "severity": "alta"
            })

    # Revenue growth decelerazione
    rev_list = fin.get("revenue_annual", [])
    if len(rev_list) >= 3 and rev_list[1] and rev_list[2]:
        g1 = (rev_list[0] - rev_list[1]) / abs(rev_list[1])
        g2 = (rev_list[1] - rev_list[2]) / abs(rev_list[2])
        if g2 > 0.10 and g1 < g2 * 0.5:
            red_flags.append({
                "flag":     "Forte decelerazione della crescita dei ricavi",
                "detail":   f"Crescita: {round(g2*100,1)}% → {round(g1*100,1)}%.",
                "severity": "media"
            })

    # P/E elevato
    pe     = info.get("pe_trailing")
    pe_fwd = info.get("pe_forward")
    if pe and pe > 50:
        red_flags.append({
            "flag":     f"P/E elevato ({round(pe,1)}x)",
            "detail":   "Valutazione premium — il mercato sconta aspettative di crescita molto alte.",
            "severity": "media"
        })
    if pe and pe_fwd and pe_fwd < pe * 0.8:
        green_flags.append({
            "flag":     f"P/E Forward molto inferiore al trailing ({round(pe_fwd,1)}x vs {round(pe,1)}x)",
            "detail":   "Il mercato si aspetta forte crescita degli utili.",
            "severity": "positiva"
        })

    # ROIC
    roic = metrics.get("roic")
    if roic:
        if roic > 20:
            green_flags.append({
                "flag":     f"ROIC eccellente ({round(roic,1)}%)",
                "detail":   "ROIC >20% indica che l'azienda crea valore significativo sul capitale investito.",
                "severity": "positiva"
            })
        elif roic < 5:
            red_flags.append({
                "flag":     f"ROIC basso ({round(roic,1)}%)",
                "detail":   "ROIC <5% può indicare che l'azienda non crea valore economico reale.",
                "severity": "media"
            })

    # Interest Coverage
    ic = metrics.get("interest_coverage")
    if ic:
        if ic < 2:
            red_flags.append({
                "flag":     f"Interest Coverage pericoloso ({round(ic,1)}x)",
                "detail":   "L'azienda copre gli interessi meno di 2x. Rischio stress finanziario.",
                "severity": "alta"
            })
        elif ic > 10:
            green_flags.append({
                "flag":     f"Interest Coverage eccellente ({round(ic,1)}x)",
                "detail":   "L'azienda copre gli interessi >10x. Solidità finanziaria elevata.",
                "severity": "positiva"
            })

    # Analyst upside
    upside = metrics.get("analyst_upside")
    if upside:
        if upside > 20:
            green_flags.append({
                "flag":     f"Upside consensus analisti: +{round(upside,1)}%",
                "detail":   f"Il target price medio degli analisti implica un upside del {round(upside,1)}%.",
                "severity": "positiva"
            })
        elif upside < -10:
            red_flags.append({
                "flag":     f"Target analisti sotto prezzo attuale ({round(upside,1)}%)",
                "detail":   "Il consenso degli analisti vede downside dal prezzo corrente.",
                "severity": "media"
            })

    return {
        "red_flags":   red_flags,
        "green_flags": green_flags,
        "total_red":   len(red_flags),
        "total_green": len(green_flags),
    }