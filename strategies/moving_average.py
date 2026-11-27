"""Strategia 1: incrocio di medie mobili (trend following).

IDEA IN UNA FRASE
    Se il prezzo medio degli ultimi pochi giorni è sopra il prezzo medio degli
    ultimi molti giorni, il titolo "sta salendo": restiamo investiti.

COME SI CALCOLA
    media_breve_t = media dei prezzi di chiusura degli ultimi N_breve giorni
    media_lunga_t = media dei prezzi di chiusura degli ultimi N_lungo giorni
    segnale_t     = 1 se media_breve_t > media_lunga_t, altrimenti 0
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Parametro, Strategia


class MovingAverageCrossover(Strategia):
    """Incrocio di due medie mobili semplici (SMA)."""

    nome = "Incrocio di medie mobili"

    spiegazione = {
        "intuizione": (
            "I prezzi spesso si muovono a 'onde' (trend). Una media mobile "
            "smussa il rumore giornaliero. Quando la media veloce (pochi giorni) "
            "supera quella lenta (molti giorni), il trend recente è al rialzo: "
            "si compra. Quando torna sotto, si vende e si resta in liquidità."
        ),
        "formula": (
            r"SMA_N(t) = \frac{1}{N}\sum_{i=0}^{N-1} P_{t-i} \qquad "
            r"segnale(t) = \begin{cases} 1 & SMA_{breve}(t) > SMA_{lunga}(t) \\ "
            r"0 & \text{altrimenti} \end{cases}"
        ),
        "quando_funziona": (
            "Nei mercati con trend lunghi e chiari (forti rialzi o ribassi "
            "prolungati). Ti fa evitare buona parte dei crolli lunghi."
        ),
        "quando_fallisce": (
            "Nei mercati laterali (che oscillano senza direzione): i segnali "
            "arrivano in ritardo, compri alto e vendi basso più volte, e le "
            "commissioni si accumulano (il cosiddetto 'whipsaw')."
        ),
    }

    parametri = [
        Parametro("finestra_breve", "Media breve (giorni)", 5, 100, 20),
        Parametro("finestra_lunga", "Media lunga (giorni)", 20, 300, 50),
    ]
    colonne_sul_prezzo = ["media_breve", "media_lunga"]

    def __init__(self, finestra_breve: int = 20, finestra_lunga: int = 50):
        if finestra_breve < 1 or finestra_lunga < 1:
            raise ValueError("Le finestre devono essere almeno 1 giorno.")
        if finestra_breve >= finestra_lunga:
            raise ValueError("La finestra breve deve essere più corta di quella lunga.")
        self.finestra_breve = finestra_breve
        self.finestra_lunga = finestra_lunga

    @property
    def giorni_minimi(self) -> int:
        return self.finestra_lunga

    def indicatori(self, prezzi: pd.Series) -> pd.DataFrame:
        """Restituisce le due medie mobili (utili per i grafici)."""
        return pd.DataFrame(
            {
                "media_breve": prezzi.rolling(self.finestra_breve).mean(),
                "media_lunga": prezzi.rolling(self.finestra_lunga).mean(),
            }
        )

    def genera_segnali(self, prezzi: pd.Series) -> pd.Series:
        """Calcola il segnale giorno per giorno (1 = investito, 0 = fuori).

        Nota: il segnale del giorno t usa SOLO prezzi fino al giorno t compreso.
        Sarà il backtester a eseguirlo il giorno DOPO, per evitare il
        look-ahead bias (usare informazioni che non avevi ancora).
        """
        ind = self.indicatori(prezzi)
        segnale = (ind["media_breve"] > ind["media_lunga"]).astype(int)
        # Nei primi giorni la media lunga non esiste ancora (NaN):
        # il confronto dà False, quindi restiamo fuori. È il comportamento giusto.
        segnale.name = "segnale"
        return segnale
