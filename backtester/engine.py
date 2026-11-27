"""Motore di backtest: simula giorno per giorno cosa sarebbe successo.

LE REGOLE DELLA SIMULAZIONE (leggile, sono il cuore di tutto)

1. Il segnale calcolato alla chiusura del giorno t viene eseguito e diventa
   la nostra posizione a partire dal giorno t+1. Così non usiamo mai un
   prezzo che, nella realtà, non conoscevamo ancora (niente look-ahead).

2. Rendimento del titolo il giorno t:
       r_t = P_t / P_{t-1} - 1

3. Rendimento della strategia il giorno t:
       r_strategia_t = posizione_t * r_t - costi_t

4. Ogni volta che la posizione cambia paghiamo commissione + slippage
   sulla parte di capitale che "si muove":
       costi_t = |posizione_t - posizione_{t-1}| * (commissione + slippage)
   - commissione: quello che chiede il broker (es. 0,1%)
   - slippage: la differenza tra il prezzo che vedi e quello a cui riesci
     davvero a comprare/vendere (es. 0,05%)

5. Il capitale cresce in modo composto:
       capitale_t = capitale_iniziale * prodotto(1 + r_strategia)
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class BacktestResult:
    """Tutto quello che esce da un backtest."""

    giornaliero: pd.DataFrame  # una riga per giorno: prezzo, posizione, rendimenti, capitale
    operazioni: pd.DataFrame  # una riga per ogni operazione (entrata -> uscita)
    capitale_iniziale: float

    @property
    def capitale_finale(self) -> float:
        return float(self.giornaliero["capitale"].iloc[-1])

    @property
    def rendimento_totale(self) -> float:
        return self.capitale_finale / self.capitale_iniziale - 1

    @property
    def rendimento_compra_e_tieni(self) -> float:
        return float(self.giornaliero["capitale_compra_e_tieni"].iloc[-1]) / self.capitale_iniziale - 1

    @property
    def costi_totali_pagati(self) -> float:
        """Somma dei costi in euro (approssimata sul capitale del giorno prima)."""
        g = self.giornaliero
        capitale_prima = g["capitale"].shift(1).fillna(self.capitale_iniziale)
        return float((g["costi"] * capitale_prima).sum())


def run_backtest(
    prezzi: pd.Series,
    segnale: pd.Series,
    capitale_iniziale: float = 10_000.0,
    commissione: float = 0.001,
    slippage: float = 0.0005,
    con_look_ahead: bool = False,
    calcola_operazioni: bool = True,
) -> BacktestResult:
    """Simula la strategia.

    prezzi: prezzi di chiusura, indicizzati per data
    segnale: 1 = investito, 0 = fuori (stesso indice dei prezzi)
    commissione, slippage: frazioni (0.001 = 0,1%) pagate a ogni cambio di posizione
    con_look_ahead: SOLO PER DIDATTICA (pagina "Errori comuni"). Se True eseguiamo il
        segnale lo stesso giorno in cui viene calcolato, cioè usiamo il prezzo di
        chiusura di oggi per decidere di guadagnare il rendimento di... oggi. È un
        errore: mostra quanto un backtest "bara" senza volerlo.
    """
    _controlla_input(prezzi, segnale, capitale_iniziale, commissione, slippage)

    prezzi = prezzi.astype(float)
    segnale = segnale.reindex(prezzi.index).fillna(0).astype(float)

    # Regola 1: eseguiamo il segnale il giorno dopo.
    if con_look_ahead:
        posizione = segnale.copy()  # SBAGLIATO di proposito: vedi docstring
    else:
        posizione = segnale.shift(1).fillna(0.0)

    # Regola 2: rendimento del titolo (il primo giorno non c'è un "ieri": 0).
    rend_titolo = prezzi.pct_change().fillna(0.0)

    # Regola 4: costi quando la posizione cambia.
    # (il primo giorno siamo sempre fuori, quindi lì non c'è nessun cambio)
    cambio = posizione.diff().abs().fillna(0.0)
    costi = cambio * (commissione + slippage)

    # Regole 3 e 5.
    rend_strategia = posizione * rend_titolo - costi
    capitale = capitale_iniziale * (1 + rend_strategia).cumprod()
    capitale_bh = capitale_iniziale * (1 + rend_titolo).cumprod()

    giornaliero = pd.DataFrame(
        {
            "prezzo": prezzi,
            "segnale": segnale,
            "posizione": posizione,
            "rendimento_titolo": rend_titolo,
            "costi": costi,
            "rendimento_strategia": rend_strategia,
            "capitale": capitale,
            "capitale_compra_e_tieni": capitale_bh,
        }
    )
    # L'elenco delle operazioni è la parte lenta: chi fa migliaia di backtest
    # (pagina "Errori comuni") può saltarlo.
    operazioni = _estrai_operazioni(giornaliero) if calcola_operazioni else pd.DataFrame(
        columns=["entrata", "uscita", "prezzo_entrata", "prezzo_uscita", "rendimento", "chiusa"])
    return BacktestResult(giornaliero, operazioni, float(capitale_iniziale))


def _estrai_operazioni(g: pd.DataFrame) -> pd.DataFrame:
    """Elenca le operazioni: ogni periodo continuo in cui siamo investiti."""
    righe = []
    in_posizione = False
    entrata_data = None
    capitale_entrata = None

    for i, (data, riga) in enumerate(g.iterrows()):
        if not in_posizione and riga["posizione"] > 0:
            in_posizione = True
            entrata_data = data
            # Capitale la sera prima di entrare (prima dei costi di entrata).
            # i è sempre >= 1: il primo giorno la posizione è 0 per costruzione.
            capitale_entrata = g["capitale"].iloc[i - 1]
        elif in_posizione and riga["posizione"] == 0:
            righe.append(_riga_operazione(g, entrata_data, capitale_entrata, data, chiusa=True))
            in_posizione = False

    if in_posizione:  # operazione ancora aperta all'ultimo giorno
        righe.append(_riga_operazione(g, entrata_data, capitale_entrata, g.index[-1], chiusa=False))

    colonne = ["entrata", "uscita", "prezzo_entrata", "prezzo_uscita", "rendimento", "chiusa"]
    return pd.DataFrame(righe, columns=colonne)


def _riga_operazione(g, entrata, capitale_entrata, uscita, chiusa):
    # Si entra al prezzo di chiusura del giorno PRIMA del primo giorno in posizione,
    # e si esce al prezzo di chiusura del giorno prima del primo giorno fuori.
    pos_entrata = g.index.get_loc(entrata)
    pos_uscita = g.index.get_loc(uscita)
    prezzo_entrata = g["prezzo"].iloc[max(pos_entrata - 1, 0)]
    prezzo_uscita = g["prezzo"].iloc[pos_uscita - 1] if chiusa else g["prezzo"].iloc[pos_uscita]
    # Il rendimento netto include i costi di entrata e di uscita.
    capitale_uscita = g["capitale"].iloc[pos_uscita]
    return {
        "entrata": entrata,
        "uscita": uscita,
        "prezzo_entrata": float(prezzo_entrata),
        "prezzo_uscita": float(prezzo_uscita),
        "rendimento": float(capitale_uscita / capitale_entrata - 1),
        "chiusa": chiusa,
    }


def _controlla_input(prezzi, segnale, capitale_iniziale, commissione, slippage):
    if not isinstance(prezzi, pd.Series) or prezzi.empty:
        raise ValueError("Servono dei prezzi (una pandas Series non vuota).")
    if prezzi.isna().any():
        raise ValueError("I prezzi contengono valori mancanti (NaN): puliscili prima.")
    if (prezzi <= 0).any():
        raise ValueError("I prezzi devono essere positivi.")
    if capitale_iniziale <= 0:
        raise ValueError("Il capitale iniziale deve essere positivo.")
    if commissione < 0 or slippage < 0:
        raise ValueError("Commissione e slippage non possono essere negativi.")
    valori = set(segnale.dropna().unique())
    if not valori <= {0, 1}:
        raise ValueError(f"Il segnale deve contenere solo 0 e 1, trovato: {sorted(valori)}")
