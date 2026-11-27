"""Strategia 2: momentum (time-series momentum).

IDEA IN UNA FRASE
    Se negli ultimi N giorni il prezzo è salito, è probabile che continui a
    salire ancora un po': restiamo investiti finché il rendimento recente
    resta sopra una soglia.
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Parametro, Strategia


class Momentum(Strategia):
    nome = "Momentum"

    spiegazione = {
        "intuizione": (
            "Gli investitori reagiscono alle notizie lentamente e tendono a seguire la "
            "folla: ciò che è salito di recente spesso continua a salire per un po'. "
            "Guardiamo il rendimento degli ultimi N giorni: se è positivo (sopra la "
            "soglia) stiamo dentro, altrimenti fuori. È una delle 'anomalie' di mercato "
            "più studiate dagli accademici."
        ),
        "formula": (
            r"mom_N(t) = \frac{P_t}{P_{t-N}} - 1 \qquad "
            r"segnale(t) = \begin{cases} 1 & mom_N(t) > soglia \\ 0 & \text{altrimenti} \end{cases}"
        ),
        "quando_funziona": (
            "Con trend lunghi e persistenti, su orizzonti tipici di 3-12 mesi. Funziona "
            "spesso meglio su un paniere di molti titoli che su uno solo."
        ),
        "quando_fallisce": (
            "Nelle inversioni brusche ('momentum crash'): dopo un forte ribasso il "
            "mercato rimbalza velocemente, ma il momentum è ancora negativo e ti tiene "
            "fuori proprio durante la risalita."
        ),
    }

    parametri = [
        Parametro("finestra", "Periodo di osservazione (giorni)", 10, 300, 126,
                  aiuto="126 giorni di borsa ≈ 6 mesi; 252 ≈ 1 anno."),
        Parametro("soglia", "Soglia di rendimento (%)", -10.0, 20.0, 0.0, passo=0.5,
                  aiuto="Entro solo se il rendimento del periodo supera questa soglia."),
    ]
    colonne_sotto = ["momentum_%"]

    def __init__(self, finestra: int = 126, soglia: float = 0.0):
        if finestra < 2:
            raise ValueError("Il periodo deve essere di almeno 2 giorni.")
        self.finestra = int(finestra)
        self.soglia = float(soglia)  # in percentuale, es. 5 = +5%

    @property
    def giorni_minimi(self) -> int:
        return self.finestra

    def livelli_sotto(self):
        return [(self.soglia, "soglia")]

    def indicatori(self, prezzi: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({"momentum_%": (prezzi / prezzi.shift(self.finestra) - 1) * 100})

    def genera_segnali(self, prezzi: pd.Series) -> pd.Series:
        mom = self.indicatori(prezzi)["momentum_%"]
        segnale = (mom > self.soglia).astype(int)  # NaN all'inizio → False → fuori
        segnale.name = "segnale"
        return segnale
