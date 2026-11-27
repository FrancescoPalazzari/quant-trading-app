"""Metriche: i numeri che dicono se una strategia è buona DAVVERO.

Il rendimento da solo non basta. Due strategie che fanno +100% possono
essere diversissime: una sale piano e costante, l'altra perde il 70% a metà
strada (e nella realtà quasi nessuno resisterebbe senza vendere nel panico).
Per questo misuriamo anche il RISCHIO.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

GIORNI_PER_ANNO = 365.25

SPIEGAZIONI = {
    "Rendimento totale": "Quanto è cresciuto il capitale dall'inizio alla fine. +100% vuol dire raddoppiato.",
    "Rendimento annuo (CAGR)": (
        "Il rendimento 'medio' di ogni anno, con l'interesse composto. Serve a confrontare "
        "periodi di lunghezza diversa: +100% in 2 anni è molto meglio di +100% in 10 anni."
    ),
    "Volatilità annua": (
        "Quanto 'ballano' i rendimenti giornalieri, riportato su base annua. È la misura più "
        "comune del rischio: più è alta, più il percorso è accidentato."
    ),
    "Sharpe ratio": (
        "Rendimento diviso volatilità: quanto guadagni per ogni unità di rischio che corri. "
        "Indicativamente: sotto 0,5 scarso, intorno a 1 buono, sopra 2 eccezionale "
        "(e da guardare con sospetto in un backtest!)."
    ),
    "Max drawdown": (
        "La perdita peggiore da un massimo al minimo successivo. Esempio: il capitale sale a "
        "20.000 e poi scende a 12.000 → drawdown del -40%. È il 'dolore' massimo che avresti "
        "dovuto sopportare."
    ),
    "Win rate": (
        "La percentuale di operazioni chiuse in guadagno. Attenzione: un win rate basso non è "
        "per forza un male, se le operazioni vincenti guadagnano molto più di quanto perdono "
        "le perdenti (succede spesso con il trend following)."
    ),
    "Guadagno medio": (
        "Quanto rende in media un'operazione VINCENTE (costi inclusi)."
    ),
    "Perdita media": (
        "Quanto perde in media un'operazione PERDENTE. Confrontala con il guadagno medio: "
        "un win rate alto con perdite medie molto più grandi dei guadagni medi è un "
        "campanello d'allarme (tante piccole vincite, poche perdite che cancellano tutto)."
    ),
    "Tempo investito": (
        "Percentuale dei giorni in cui la strategia era nel mercato. Il resto del tempo il "
        "capitale è fermo in liquidità (in questa app non rende nulla)."
    ),
}


def periodi_per_anno(indice: pd.DatetimeIndex) -> float:
    """Quante osservazioni ci sono in un anno.

    Le azioni si scambiano circa 252 giorni l'anno, le cripto 365.
    Invece di indovinare, lo misuriamo dai dati.
    """
    if len(indice) < 2:
        return 252.0
    anni = (indice[-1] - indice[0]).days / GIORNI_PER_ANNO
    if anni <= 0:
        return 252.0
    return (len(indice) - 1) / anni


def rendimento_totale(capitale: pd.Series) -> float:
    return float(capitale.iloc[-1] / capitale.iloc[0] - 1)


def rendimento_annuo(capitale: pd.Series) -> float:
    """CAGR = (capitale_finale / capitale_iniziale) ^ (1 / anni) - 1"""
    anni = (capitale.index[-1] - capitale.index[0]).days / GIORNI_PER_ANNO
    if anni <= 0:
        return float("nan")
    return float((capitale.iloc[-1] / capitale.iloc[0]) ** (1 / anni) - 1)


def volatilita_annua(rendimenti: pd.Series, ppa: float) -> float:
    """Deviazione standard dei rendimenti giornalieri × radice(periodi per anno)."""
    r = rendimenti.iloc[1:]  # il primo giorno è sempre 0 per costruzione: lo saltiamo
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * math.sqrt(ppa))


def sharpe_ratio(rendimenti: pd.Series, ppa: float, tasso_privo_rischio: float = 0.0) -> float:
    """(media dei rendimenti in eccesso / loro deviazione standard) × radice(periodi per anno).

    tasso_privo_rischio: rendimento annuo 'sicuro' (es. titoli di Stato), 0 di default.
    """
    r = rendimenti.iloc[1:] - tasso_privo_rischio / ppa
    if len(r) < 2:
        return float("nan")
    dev = r.std(ddof=1)
    if dev == 0 or np.isnan(dev):
        return float("nan")
    return float(r.mean() / dev * math.sqrt(ppa))


def serie_drawdown(capitale: pd.Series) -> pd.Series:
    """Per ogni giorno: quanto siamo sotto il massimo raggiunto fino a quel giorno."""
    return capitale / capitale.cummax() - 1


def max_drawdown(capitale: pd.Series) -> float:
    return float(serie_drawdown(capitale).min())


def win_rate(operazioni: pd.DataFrame) -> float:
    """Quota di operazioni CHIUSE con rendimento positivo (costi inclusi)."""
    if operazioni.empty:
        return float("nan")
    chiuse = operazioni[operazioni["chiusa"]]
    if chiuse.empty:
        return float("nan")
    return float((chiuse["rendimento"] > 0).mean())


def guadagno_medio(operazioni: pd.DataFrame) -> float:
    """Rendimento medio delle operazioni chiuse in guadagno."""
    if operazioni.empty:
        return float("nan")
    vinte = operazioni[operazioni["chiusa"] & (operazioni["rendimento"] > 0)]
    return float(vinte["rendimento"].mean()) if not vinte.empty else float("nan")


def perdita_media(operazioni: pd.DataFrame) -> float:
    """Rendimento medio delle operazioni chiuse in perdita (numero negativo)."""
    if operazioni.empty:
        return float("nan")
    perse = operazioni[operazioni["chiusa"] & (operazioni["rendimento"] <= 0)]
    return float(perse["rendimento"].mean()) if not perse.empty else float("nan")


def calcola_metriche(risultato, tasso_privo_rischio: float = 0.0) -> pd.DataFrame:
    """Tabella di confronto: strategia contro 'compra e tieni'."""
    g = risultato.giornaliero
    ppa = periodi_per_anno(g.index)

    def riga(capitale, rendimenti):
        return {
            "Rendimento totale": rendimento_totale(capitale),
            "Rendimento annuo (CAGR)": rendimento_annuo(capitale),
            "Volatilità annua": volatilita_annua(rendimenti, ppa),
            "Sharpe ratio": sharpe_ratio(rendimenti, ppa, tasso_privo_rischio),
            "Max drawdown": max_drawdown(capitale),
        }

    strategia = riga(g["capitale"], g["rendimento_strategia"])
    strategia["Win rate"] = win_rate(risultato.operazioni)
    strategia["Guadagno medio"] = guadagno_medio(risultato.operazioni)
    strategia["Perdita media"] = perdita_media(risultato.operazioni)
    # abs(): nel pairs trading la posizione può essere -1 (short): conta come investito.
    strategia["Tempo investito"] = float(g["posizione"].abs().mean())

    bh = riga(g["capitale_compra_e_tieni"], g["rendimento_titolo"])
    bh["Win rate"] = float("nan")  # una sola 'operazione': non ha senso
    bh["Guadagno medio"] = float("nan")
    bh["Perdita media"] = float("nan")
    bh["Tempo investito"] = 1.0

    return pd.DataFrame({"Strategia": strategia, "Compra e tieni": bh})
