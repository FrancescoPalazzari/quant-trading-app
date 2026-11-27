"""Strategia 6: pairs trading (cointegrazione).

IDEA IN UNA FRASE
    Due titoli "gemelli" (es. Coca-Cola e Pepsi) si muovono insieme. Quando
    uno si allontana troppo dall'altro, compro quello "rimasto indietro" e
    vendo allo scoperto quello "andato avanti", scommettendo che tornino vicini.

Questa strategia è diversa dalle altre: lavora su DUE titoli e può essere
anche "short" (vendita allo scoperto: guadagni se il prezzo scende).
Il segnale quindi vale:
    +1 = long sullo spread  (compro A, vendo B)
    -1 = short sullo spread (vendo A, compro B)
     0 = fuori

IL PUNTO PIÙ DELICATO: IL LOOK-AHEAD BIAS
    Per sapere "quanto B" comprare per ogni unità di A (il rapporto di
    copertura, beta) e per verificare che i due titoli siano davvero legati,
    serve una regressione. Se la facessimo su TUTTI i dati, useremmo il
    futuro per decidere il passato. Per questo dividiamo la storia in due:
      1. periodo di FORMAZIONE: stimiamo beta e facciamo il test;
      2. periodo di TRADING: usiamo quel beta, senza più toccarlo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from strategies.base import Parametro

SPIEGAZIONE = {
    "intuizione": (
        "Alcuni titoli sono legati da motivi economici: stesso settore, stessi clienti, "
        "stesse materie prime. Nel lungo periodo la loro distanza (lo 'spread') tende a "
        "restare stabile. Se oggi lo spread è molto più largo del normale, scommettiamo "
        "che si richiuda: compriamo il titolo rimasto indietro e vendiamo allo scoperto "
        "quello andato avanti. Se il mercato intero crolla, una gamba perde e l'altra "
        "guadagna: per questo si chiama strategia 'market neutral'."
    ),
    "formula": (
        r"\ln A_t = \alpha + \beta \ln B_t + \varepsilon_t \qquad "
        r"spread_t = \ln A_t - \beta \ln B_t \qquad "
        r"z_t = \frac{spread_t - \text{media}_N}{\text{dev.std}_N}"
    ),
    "quando_funziona": (
        "Quando i due titoli sono davvero cointegrati, cioè lo spread torna sempre verso "
        "la sua media. Il test di Engle-Granger (p-value sotto 0,05) è un indizio, non una "
        "garanzia."
    ),
    "quando_fallisce": (
        "Quando il legame si rompe (una fusione, uno scandalo, un cambio di business): lo "
        "spread si allarga e non torna più. Inoltre due titoli 'correlati' non sono per "
        "forza 'cointegrati': possono salire insieme e allontanarsi per sempre."
    ),
}

PARAMETRI = [
    Parametro("quota_formazione", "Quota di storia per la formazione (%)", 20, 80, 50, passo=5,
              aiuto="Su questa prima parte stimiamo beta e facciamo il test. Si fa trading solo dopo."),
    Parametro("finestra_z", "Finestra dello z-score (giorni)", 10, 250, 60),
    Parametro("z_entrata", "Entra quando |z| supera", 1.0, 4.0, 2.0, passo=0.1),
    Parametro("z_uscita", "Esci quando |z| scende sotto", 0.0, 2.0, 0.5, passo=0.1),
]


@dataclass
class AnalisiCoppia:
    """Tutto quello che serve per capire e simulare la coppia."""

    beta: float                 # rapporto di copertura
    alfa: float
    p_value: float              # test di cointegrazione (sul periodo di formazione)
    correlazione: float         # correlazione dei rendimenti giornalieri (formazione)
    inizio_trading: pd.Timestamp
    dati: pd.DataFrame          # prezzi, spread, z-score, segnale


def allinea_prezzi(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """Tiene solo i giorni in cui entrambi i titoli hanno un prezzo.

    Serve ad esempio se mescoli un'azione (borsa chiusa nel weekend) e una cripto.
    """
    df = pd.concat({"A": a, "B": b}, axis=1, join="inner").dropna()
    if len(df) < 60:
        raise ValueError("Troppi pochi giorni in comune tra i due titoli.")
    return df


def stima_beta(log_a: pd.Series, log_b: pd.Series) -> tuple[float, float]:
    """Regressione lineare (minimi quadrati): ln A = alfa + beta * ln B."""
    beta, alfa = np.polyfit(log_b.to_numpy(), log_a.to_numpy(), 1)
    return float(beta), float(alfa)


def test_cointegrazione(log_a: pd.Series, log_b: pd.Series) -> float:
    """p-value del test di Engle-Granger. Piccolo (< 0,05) = probabile cointegrazione."""
    from statsmodels.tsa.stattools import coint  # import qui: è una libreria pesante

    _, p_value, _ = coint(log_a, log_b)
    return float(p_value)


def segnale_pairs(z: pd.Series, z_entrata: float, z_uscita: float) -> pd.Series:
    """Segnale -1 / 0 / +1 con memoria.

    - fuori e z > +entrata  → -1 (spread troppo alto: vendo A, compro B)
    - fuori e z < -entrata  → +1 (spread troppo basso: compro A, vendo B)
    - dentro e |z| < uscita → 0  (lo spread è tornato normale: chiudo)
    """
    valori = []
    stato = 0
    for valore in z.to_numpy():
        if np.isnan(valore):
            valori.append(stato)  # nessuna informazione nuova: resto come sono
            continue
        if stato == 0:
            if valore > z_entrata:
                stato = -1
            elif valore < -z_entrata:
                stato = 1
        elif abs(valore) < z_uscita:
            stato = 0
        valori.append(stato)
    return pd.Series(valori, index=z.index, name="segnale")


def analizza_coppia(
    prezzi_a: pd.Series,
    prezzi_b: pd.Series,
    quota_formazione: float = 50,
    finestra_z: int = 60,
    z_entrata: float = 2.0,
    z_uscita: float = 0.5,
) -> AnalisiCoppia:
    if not 0 <= z_uscita < z_entrata:
        raise ValueError("Serve 0 ≤ soglia di uscita < soglia di entrata.")
    if not 10 <= quota_formazione <= 90:
        raise ValueError("La quota di formazione deve essere tra 10% e 90%.")

    df = allinea_prezzi(prezzi_a, prezzi_b)
    log_a, log_b = np.log(df["A"]), np.log(df["B"])

    # 1. Periodo di formazione: stimo beta e faccio il test SOLO qui.
    n_form = int(len(df) * quota_formazione / 100)
    if n_form < 30 or len(df) - n_form < finestra_z + 10:
        raise ValueError("Periodo troppo corto per questi parametri: allarga le date.")
    beta, alfa = stima_beta(log_a.iloc[:n_form], log_b.iloc[:n_form])
    p_value = test_cointegrazione(log_a.iloc[:n_form], log_b.iloc[:n_form])
    correlazione = float(df.iloc[:n_form].pct_change().corr().iloc[0, 1])

    # 2. Spread e z-score su tutta la storia, ma con il beta "vecchio".
    #    La media e la deviazione standard sono mobili: usano solo il passato.
    spread = log_a - beta * log_b
    media = spread.rolling(finestra_z).mean()
    dev = spread.rolling(finestra_z).std()
    z = (spread - media) / dev

    # 3. Segnali solo nel periodo di trading.
    inizio_trading = df.index[n_form]
    z_trading = z.copy()
    z_trading[df.index < inizio_trading] = np.nan
    segnale = segnale_pairs(z_trading, z_entrata, z_uscita)

    dati = df.assign(spread=spread, z=z, segnale=segnale)
    return AnalisiCoppia(beta, alfa, p_value, correlazione, inizio_trading, dati)
