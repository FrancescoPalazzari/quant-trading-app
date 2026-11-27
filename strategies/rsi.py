"""Strategia 3: mean reversion con l'RSI.

IDEA IN UNA FRASE
    Quando un titolo è sceso troppo e troppo in fretta ("ipervenduto"),
    spesso rimbalza: compriamo il calo e rivendiamo al rimbalzo.
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Parametro, Strategia, segnale_con_memoria


def calcola_rsi(prezzi: pd.Series, periodo: int = 14) -> pd.Series:
    """RSI di Wilder: un numero da 0 a 100.

    1. Ogni giorno separo la variazione in 'guadagno' (se positiva) e 'perdita'.
    2. Faccio una media mobile 'smussata' di guadagni e perdite.
    3. RS = media guadagni / media perdite;   RSI = 100 - 100 / (1 + RS)

    RSI vicino a 100 = quasi solo giorni di rialzo; vicino a 0 = quasi solo ribassi.
    """
    variazione = prezzi.diff()
    guadagni = variazione.clip(lower=0)
    perdite = -variazione.clip(upper=0)
    # La media di Wilder è una media esponenziale con peso 1/periodo.
    media_g = guadagni.ewm(alpha=1 / periodo, adjust=False, min_periods=periodo).mean()
    media_p = perdite.ewm(alpha=1 / periodo, adjust=False, min_periods=periodo).mean()
    rs = media_g / media_p
    rsi = 100 - 100 / (1 + rs)
    # Se non ci sono state perdite (media_p = 0) l'RSI è 100 per definizione;
    # se il prezzo è rimasto proprio fermo (niente guadagni né perdite), 50.
    rsi = rsi.where(media_p != 0, 100.0)
    rsi = rsi.where((media_p != 0) | (media_g != 0), 50.0)
    rsi[media_g.isna()] = float("nan")
    return rsi


class RSIMeanReversion(Strategia):
    nome = "Mean reversion: RSI"

    spiegazione = {
        "intuizione": (
            "Dopo una serie di ribassi forti e ravvicinati, spesso i venditori si "
            "'esauriscono' e il prezzo rimbalza verso la media. L'RSI misura quanto "
            "sono stati dominanti i ribassi recenti: sotto 30 si parla di ipervenduto. "
            "Compriamo lì e rivendiamo quando l'RSI torna sopra la soglia di uscita."
        ),
        "formula": (
            r"RS = \frac{\text{media guadagni}_{N}}{\text{media perdite}_{N}} \qquad "
            r"RSI = 100 - \frac{100}{1 + RS}"
        ),
        "quando_funziona": (
            "Nei mercati laterali o che salgono lentamente con piccoli ribassi "
            "temporanei (indici azionari ampi in fasi tranquille). Win rate di solito alto."
        ),
        "quando_fallisce": (
            "Nei crolli veri: 'ipervenduto' può diventare ancora più ipervenduto. "
            "Compri presto e resti dentro mentre il prezzo continua a scendere. "
            "Molte piccole vincite, poche perdite grandi: il contrario del trend following."
        ),
    }

    parametri = [
        Parametro("periodo", "Periodo RSI (giorni)", 2, 30, 14),
        Parametro("soglia_acquisto", "Compra se RSI scende sotto", 5, 50, 30),
        Parametro("soglia_vendita", "Vendi se RSI sale sopra", 40, 95, 55),
    ]
    colonne_sotto = ["RSI"]

    def __init__(self, periodo: int = 14, soglia_acquisto: float = 30, soglia_vendita: float = 55):
        if periodo < 2:
            raise ValueError("Il periodo RSI deve essere almeno 2.")
        if not 0 < soglia_acquisto < soglia_vendita < 100:
            raise ValueError("Serve 0 < soglia di acquisto < soglia di vendita < 100.")
        self.periodo = int(periodo)
        self.soglia_acquisto = float(soglia_acquisto)
        self.soglia_vendita = float(soglia_vendita)

    @property
    def giorni_minimi(self) -> int:
        return self.periodo + 1

    def livelli_sotto(self):
        return [(self.soglia_acquisto, "compra"), (self.soglia_vendita, "vendi")]

    def indicatori(self, prezzi: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({"RSI": calcola_rsi(prezzi, self.periodo)})

    def genera_segnali(self, prezzi: pd.Series) -> pd.Series:
        rsi = self.indicatori(prezzi)["RSI"]
        return segnale_con_memoria(entrata=rsi < self.soglia_acquisto,
                                   uscita=rsi > self.soglia_vendita)
