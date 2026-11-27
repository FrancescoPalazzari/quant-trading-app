"""Strategia 4: mean reversion con le Bande di Bollinger.

IDEA IN UNA FRASE
    Disegno un 'corridoio' attorno alla media: quando il prezzo esce sotto il
    corridoio è "troppo basso", compro; quando torna alla media, rivendo.
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Parametro, Strategia, segnale_con_memoria


class BollingerMeanReversion(Strategia):
    nome = "Mean reversion: Bande di Bollinger"

    spiegazione = {
        "intuizione": (
            "La banda centrale è una media mobile. Le bande superiore e inferiore stanno "
            "a k deviazioni standard di distanza: si allargano quando il mercato è "
            "agitato e si stringono quando è calmo. Se il prezzo chiude sotto la banda "
            "inferiore, si è allontanato 'troppo' dal normale: scommettiamo che torni "
            "verso la media."
        ),
        "formula": (
            r"centro_t = SMA_N(t) \qquad banda_{\pm} = centro_t \pm k \cdot \sigma_N(t)"
            r"\qquad \text{entra se } P_t < banda_-, \ \text{esci se } P_t \geq centro_t"
        ),
        "quando_funziona": (
            "Quando il prezzo oscilla attorno a un valore stabile, senza un trend forte."
        ),
        "quando_fallisce": (
            "Quando parte un trend al ribasso: il prezzo 'cammina' lungo la banda "
            "inferiore per settimane e ogni acquisto perde ancora. Uscire dalla banda "
            "non vuol dire per forza 'troppo basso': può voler dire 'qualcosa è cambiato'."
        ),
    }

    parametri = [
        Parametro("finestra", "Finestra della media (giorni)", 5, 100, 20),
        Parametro("k", "Larghezza bande (deviazioni standard)", 1.0, 3.5, 2.0, passo=0.1),
    ]
    colonne_sul_prezzo = ["banda_superiore", "centro", "banda_inferiore"]

    def __init__(self, finestra: int = 20, k: float = 2.0):
        if finestra < 2:
            raise ValueError("La finestra deve essere di almeno 2 giorni.")
        if k <= 0:
            raise ValueError("k deve essere positivo.")
        self.finestra = int(finestra)
        self.k = float(k)

    @property
    def giorni_minimi(self) -> int:
        return self.finestra

    def indicatori(self, prezzi: pd.Series) -> pd.DataFrame:
        centro = prezzi.rolling(self.finestra).mean()
        dev = prezzi.rolling(self.finestra).std(ddof=0)
        return pd.DataFrame({
            "banda_superiore": centro + self.k * dev,
            "centro": centro,
            "banda_inferiore": centro - self.k * dev,
        })

    def genera_segnali(self, prezzi: pd.Series) -> pd.Series:
        ind = self.indicatori(prezzi)
        return segnale_con_memoria(entrata=prezzi < ind["banda_inferiore"],
                                   uscita=prezzi >= ind["centro"])
