"""Scaricare i prezzi storici con yfinance (dati gratuiti di Yahoo Finance)."""
from __future__ import annotations

import pandas as pd


def scarica_prezzi(ticker: str, inizio: str, fine: str) -> pd.Series:
    """Restituisce i prezzi di chiusura *aggiustati* del ticker.

    'Aggiustati' vuol dire corretti per dividendi e split: senza questa
    correzione uno split 2:1 sembrerebbe un crollo del 50%!

    Esempi di ticker: "SPY" (ETF S&P 500), "AAPL" (Apple), "BTC-USD" (Bitcoin),
    "ENI.MI" (Eni su Borsa Italiana).
    """
    import yfinance as yf  # import qui: così i test non richiedono internet

    dati = yf.download(ticker, start=inizio, end=fine, auto_adjust=True, progress=False)
    if dati is None or dati.empty:
        raise ValueError(f"Nessun dato trovato per '{ticker}'. Controlla il simbolo e le date.")

    chiusura = dati["Close"]
    # Le versioni recenti di yfinance restituiscono una tabella con una colonna
    # per ticker anche se ne chiedi uno solo: prendiamo quella colonna.
    if isinstance(chiusura, pd.DataFrame):
        chiusura = chiusura.iloc[:, 0]

    chiusura = chiusura.dropna()
    chiusura.name = ticker
    return chiusura
