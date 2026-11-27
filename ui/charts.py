"""Grafici con plotly. (Nella Fase 2 aggiungeremo drawdown e altro.)"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def grafico_prezzo_e_segnali(giornaliero: pd.DataFrame, strategia, indicatori: pd.DataFrame) -> go.Figure:
    """Prezzo, indicatori della strategia e frecce di acquisto/vendita.

    Se la strategia ha indicatori su una scala diversa dal prezzo (es. RSI da 0 a
    100), li disegniamo in un secondo pannello sotto, con l'asse del tempo condiviso.
    """
    sotto = [c for c in strategia.colonne_sotto if c in indicatori]
    if sotto:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                            vertical_spacing=0.04)
    else:
        fig = make_subplots(rows=1, cols=1)

    fig.add_trace(go.Scatter(x=giornaliero.index, y=giornaliero["prezzo"], name="Prezzo",
                             line=dict(color="#888")), row=1, col=1)
    for col in strategia.colonne_sul_prezzo:
        fig.add_trace(go.Scatter(x=indicatori.index, y=indicatori[col], name=_bello(col),
                                 line=dict(width=1.3)), row=1, col=1)

    # Il segnale passa da 0 a 1 alla chiusura di un giorno: in questa
    # simulazione compriamo a quel prezzo di chiusura e siamo investiti dal
    # giorno dopo. Le frecce stanno quindi sul giorno in cui cambia il segnale.
    cambio = giornaliero["segnale"].diff()
    acquisti = giornaliero[cambio > 0]
    vendite = giornaliero[cambio < 0]
    fig.add_trace(go.Scatter(x=acquisti.index, y=acquisti["prezzo"], mode="markers",
                             name="Acquisto", marker=dict(symbol="triangle-up", size=11, color="green")),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=vendite.index, y=vendite["prezzo"], mode="markers",
                             name="Vendita", marker=dict(symbol="triangle-down", size=11, color="red")),
                  row=1, col=1)

    for col in sotto:
        fig.add_trace(go.Scatter(x=indicatori.index, y=indicatori[col], name=_bello(col),
                                 line=dict(width=1.3, color="#a78bfa")), row=2, col=1)
    for valore, etichetta in (strategia.livelli_sotto() if sotto else []):
        fig.add_hline(y=valore, line_dash="dot", line_color="#999", row=2, col=1,
                      annotation_text=etichetta, annotation_position="top left")

    fig.update_layout(height=560 if sotto else 450, hovermode="x unified",
                      legend=dict(orientation="h", y=1.08), margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _bello(nome_colonna: str) -> str:
    """'media_breve' → 'Media breve'"""
    return nome_colonna.replace("_", " ").capitalize()


def grafico_capitale(giornaliero: pd.DataFrame) -> go.Figure:
    """Curva del capitale: strategia contro 'compra e tieni'."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=giornaliero.index, y=giornaliero["capitale"], name="Strategia"))
    fig.add_trace(go.Scatter(x=giornaliero.index, y=giornaliero["capitale_compra_e_tieni"],
                             name="Compra e tieni", line=dict(dash="dash")))
    fig.update_layout(height=350, hovermode="x unified", yaxis_title="Capitale",
                      legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=40, b=10))
    return fig


def grafico_drawdown(giornaliero: pd.DataFrame) -> go.Figure:
    """Quanto si è sotto il massimo precedente, giorno per giorno (in %)."""
    from backtester.metrics import serie_drawdown

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=giornaliero.index, y=serie_drawdown(giornaliero["capitale"]) * 100,
                             name="Strategia", fill="tozeroy"))
    fig.add_trace(go.Scatter(x=giornaliero.index,
                             y=serie_drawdown(giornaliero["capitale_compra_e_tieni"]) * 100,
                             name="Compra e tieni", line=dict(dash="dash")))
    fig.update_layout(height=300, hovermode="x unified", yaxis_title="Drawdown (%)",
                      yaxis_ticksuffix="%", legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def grafico_coppia(analisi, nome_a: str, nome_b: str, z_entrata: float, z_uscita: float) -> go.Figure:
    """Sopra: i due prezzi normalizzati a 100. Sotto: lo z-score dello spread con le soglie."""
    d = analisi.dati
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45],
                        vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=d.index, y=d["A"] / d["A"].iloc[0] * 100, name=nome_a), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["B"] / d["B"].iloc[0] * 100, name=nome_b), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["z"], name="z-score spread",
                             line=dict(width=1.2, color="#a78bfa")), row=2, col=1)

    for livello, testo in [(z_entrata, "entra (short spread)"), (-z_entrata, "entra (long spread)"),
                           (z_uscita, "esci"), (-z_uscita, "")]:
        fig.add_hline(y=livello, line_dash="dot", line_color="#999", row=2, col=1,
                      annotation_text=testo, annotation_position="top left")

    cambio = d["segnale"].diff().fillna(0)
    aperture = d[(cambio != 0) & (d["segnale"] != 0)]
    chiusure = d[(cambio != 0) & (d["segnale"] == 0)]
    fig.add_trace(go.Scatter(x=aperture.index, y=aperture["z"], mode="markers", name="Apertura",
                             marker=dict(symbol="circle", size=8, color="green")), row=2, col=1)
    fig.add_trace(go.Scatter(x=chiusure.index, y=chiusure["z"], mode="markers", name="Chiusura",
                             marker=dict(symbol="x", size=8, color="red")), row=2, col=1)

    fig.add_vrect(x0=d.index[0], x1=analisi.inizio_trading, fillcolor="gray", opacity=0.15,
                  line_width=0, row="all", col=1)
    fig.update_yaxes(title_text="Prezzo (base 100)", row=1, col=1)
    fig.update_yaxes(title_text="z-score", row=2, col=1)
    fig.update_layout(height=600, hovermode="x unified", legend=dict(orientation="h", y=1.08),
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig
