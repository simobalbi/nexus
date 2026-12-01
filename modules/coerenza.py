"""NEXUS · controlli di coerenza sui dati di bilancio.
I numeri di Yahoo sono quelli ufficiali, ma alcuni ingannano: plusvalenze una tantum, utili rettificati confrontati con
utili contabili, storico troppo corto. Qui li segnaliamo in ambra, con la spiegazione e il numero da guardare al posto."""
import streamlit as st

TAX = 0.21


def _f(x):
    try:
        x = float(x)
        return x if x == x else None
    except Exception:
        return None


def checks(metrics, info):
    out = []
    nm, om = _f(metrics.get("net_margin")), _f(metrics.get("operating_margin"))
    fcfm = _f(metrics.get("fcf_margin"))
    if nm is not None and om is not None and om > 0 and nm > om + 3:
        ric = om * (1 - TAX)
        out.append(("Utile netto sopra quello operativo",
                    f"Margine netto {nm:.1f}% contro margine operativo {om:.1f}%: tra i due ci sono interessi e tasse, quindi di norma il netto è più basso. "
                    f"Quasi sempre è una posta straordinaria (vendita di un ramo d'azienda, plusvalenza, beneficio fiscale una tantum). "
                    f"Margine netto e crescita degli utili sono gonfiati. <b>Utile ricorrente stimato: circa {ric:.1f}% dei ricavi</b> "
                    f"(margine operativo meno tasse al {TAX:.0%})."))
        if fcfm is not None and fcfm < nm:
            out.append(("FCF/Net income basso per lo stesso motivo",
                        f"La plusvalenza entra nell'utile ma non nella cassa generata dall'attività: il rapporto risulta più basso del reale. "
                        f"Confrontato con l'utile ricorrente sarebbe circa {fcfm / ric:.2f}."))
    fe, te = _f(info.get("forward_eps")), _f(info.get("earnings_per_share"))
    if fe and te and te > 0 and fe / te - 1 > 1.0:
        out.append(("Crescita EPS attesa poco affidabile",
                    f"Utile per azione atteso {fe:.2f} contro {te:.2f} degli ultimi 12 mesi (+{(fe / te - 1):.0%}). Le stime degli analisti sono "
                    "<i>rettificate</i> (senza ammortamenti delle acquisizioni e azioni ai dipendenti), l'utile passato è <i>contabile</i>: "
                    "il confronto mescola due misure diverse e su aziende con molte acquisizioni dà numeri enormi."))
    if metrics.get("revenue_cagr_5y") is None and metrics.get("revenue_cagr_3y") is not None:
        out.append(("Crescita a 5 anni non disponibile",
                    "Yahoo fornisce solo 4 bilanci annuali: la crescita media a 5 anni non si può calcolare. Usa quella a 3 anni."))
    rg, eg = _f(info.get("revenue_growth")), _f(info.get("earnings_growth"))
    if rg is not None and eg is not None and rg > 0 and eg > 3 * rg and eg > 0.5 and not (nm is not None and om is not None and nm > om + 3):
        out.append(("Utili cresciuti molto più dei ricavi",
                    f"Utili +{eg:.0%} con ricavi +{rg:.0%}: può essere leva operativa vera, ma anche una base di partenza molto bassa "
                    "(anno precedente in perdita o quasi). Guarda il margine operativo negli anni, nel grafico qui sotto."))
    return out


def render(metrics, info):
    try:
        C = checks(metrics or {}, info or {})
    except Exception:
        return
    if not C:
        return
    html = "".join(f"<div class='red-flag' style='padding:11px 16px;margin:6px 0;font-size:.86rem;line-height:1.5;color:#C3CBDA'>"
                   f"<span style='color:#E3A857;font-weight:600'>{t}</span> · {d}</div>" for t, d in C)
    st.markdown("<div style='font-size:.64rem;letter-spacing:1.6px;color:#56627A;margin:14px 0 4px;text-transform:uppercase'>"
                "Controlli di coerenza</div>" + html, unsafe_allow_html=True)
