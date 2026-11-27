"""Cose in comune a tutte le strategie.

Ogni strategia è una classe con:
  - nome, spiegazione         → testi per l'app
  - parametri                 → la descrizione dei cursori da mostrare nell'app
  - indicatori(prezzi)        → le linee da disegnare nei grafici
  - genera_segnali(prezzi)    → 1 = investito, 0 = fuori, per ogni giorno
  - giorni_minimi             → quanti giorni di storia servono prima di poter decidere
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Parametro:
    """Descrive un parametro della strategia (diventa un cursore nell'app)."""

    nome: str        # nome dell'argomento nel codice, es. "finestra_breve"
    etichetta: str   # testo mostrato nell'app, es. "Media breve (giorni)"
    minimo: float
    massimo: float
    default: float
    passo: float = 1
    aiuto: str = ""

    @property
    def intero(self) -> bool:
        return all(float(v).is_integer() for v in (self.minimo, self.massimo, self.default, self.passo))


class Strategia:
    """Classe base: le strategie vere 'ereditano' da questa."""

    nome: str = ""
    spiegazione: dict = {}
    parametri: list[Parametro] = []

    # Colonne di indicatori() da disegnare SOPRA il prezzo (es. medie mobili)...
    colonne_sul_prezzo: list[str] = []
    # ...e colonne da disegnare in un pannello SOTTO (es. RSI, che va da 0 a 100).
    colonne_sotto: list[str] = []

    @classmethod
    def valori_default(cls) -> dict:
        return {p.nome: p.default for p in cls.parametri}

    @property
    def giorni_minimi(self) -> int:
        raise NotImplementedError

    def livelli_sotto(self) -> list[tuple[float, str]]:
        """Linee orizzontali di riferimento nel pannello sotto: (valore, etichetta)."""
        return []

    def indicatori(self, prezzi: pd.Series) -> pd.DataFrame:
        raise NotImplementedError

    def genera_segnali(self, prezzi: pd.Series) -> pd.Series:
        raise NotImplementedError


def segnale_con_memoria(entrata: pd.Series, uscita: pd.Series) -> pd.Series:
    """Trasforma due condizioni (quando entrare, quando uscire) in un segnale 0/1.

    Serve alle strategie in cui la decisione di OGGI dipende da cosa stavi
    facendo IERI. Esempio con l'RSI: compro quando RSI < 30, ma poi resto
    dentro finché RSI non supera 55, anche se nel frattempo torna a 40.

    Regole, giorno per giorno:
      - se sono fuori e scatta 'entrata' → entro
      - se sono dentro e scatta 'uscita' → esco
      - altrimenti resto come ero
    """
    entrata = entrata.fillna(False).astype(bool)
    uscita = uscita.fillna(False).astype(bool)
    valori = []
    dentro = False
    for e, u in zip(entrata.to_numpy(), uscita.to_numpy()):
        if not dentro and e:
            dentro = True
        elif dentro and u:
            dentro = False
        valori.append(1 if dentro else 0)
    return pd.Series(valori, index=entrata.index, name="segnale")
