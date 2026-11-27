"""Strategia 5: breakout (canale di Donchian).

IDEA IN UNA FRASE
    Se il prezzo supera il massimo degli ultimi N giorni, sta "rompendo" verso
    l'alto e potrebbe partire un nuovo trend: compro. Esco se scende sotto il
    minimo degli ultimi M giorni.
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Parametro, Strategia, segnale_con_memoria


class Breakout(Strategia):
    nome = "Breakout (canale di Donchian)"

    spiegazione = {
        "intuizione": (
            "Un nuovo massimo vuol dire che nessuno, negli ultimi N giorni, ha voluto "
            "pagare così tanto: se il prezzo ci arriva lo stesso, la domanda è forte. "
            "Resto dentro finché il prezzo non scende sotto il minimo degli ultimi M "
            "giorni (con M più piccolo di N, così esco prima di restituire tutto). "
            "Era il cuore del metodo dei famosi 'Turtle Traders' negli anni '80."
        ),
        "formula": (
            r"\text{entra se } P_t > \max(P_{t-N}, \dots, P_{t-1}) \qquad "
            r"\text{esci se } P_t < \min(P_{t-M}, \dots, P_{t-1})"
        ),
        "quando_funziona": (
            "Quando partono trend forti e duraturi (spesso su materie prime, valute, cripto)."
        ),
        "quando_fallisce": (
            "Con i 'falsi breakout': il prezzo supera il massimo, compri, e subito dopo "
            "torna giù. In mercati laterali succede di continuo."
        ),
    }

    parametri = [
        Parametro("finestra_entrata", "Entra sopra il massimo di (giorni)", 5, 250, 55),
        Parametro("finestra_uscita", "Esci sotto il minimo di (giorni)", 5, 250, 20),
    ]
    colonne_sul_prezzo = ["massimo_canale", "minimo_canale"]

    def __init__(self, finestra_entrata: int = 55, finestra_uscita: int = 20):
        if finestra_entrata < 2 or finestra_uscita < 2:
            raise ValueError("Le finestre devono essere di almeno 2 giorni.")
        self.finestra_entrata = int(finestra_entrata)
        self.finestra_uscita = int(finestra_uscita)

    @property
    def giorni_minimi(self) -> int:
        return max(self.finestra_entrata, self.finestra_uscita) + 1

    def indicatori(self, prezzi: pd.Series) -> pd.DataFrame:
        # shift(1): il canale usa i giorni PRIMA di oggi. Se includessimo oggi, il
        # prezzo non potrebbe mai essere "sopra il massimo", perché ne fa parte.
        return pd.DataFrame({
            "massimo_canale": prezzi.rolling(self.finestra_entrata).max().shift(1),
            "minimo_canale": prezzi.rolling(self.finestra_uscita).min().shift(1),
        })

    def genera_segnali(self, prezzi: pd.Series) -> pd.Series:
        ind = self.indicatori(prezzi)
        return segnale_con_memoria(entrata=prezzi > ind["massimo_canale"],
                                   uscita=prezzi < ind["minimo_canale"])
