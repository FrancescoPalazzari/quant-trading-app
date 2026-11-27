"""Pezzi di interfaccia usati da più pagine."""
from __future__ import annotations

from datetime import date

import streamlit as st

from backtester.metrics import SPIEGAZIONI, calcola_metriche
from data.loader import scarica_prezzi
from ui.charts import grafico_capitale, grafico_drawdown
from ui.metrics_table import formatta_metriche


@st.cache_data(show_spinner="Scarico i prezzi...")
def prezzi_in_cache(ticker: str, inizio: date, fine: date):
    # La cache evita di riscaricare gli stessi dati a ogni clic.
    return scarica_prezzi(ticker, str(inizio), str(fine))


def scarica_o_ferma(ticker: str, inizio: date, fine: date):
    """Scarica i prezzi; se qualcosa va storto mostra l'errore e ferma la pagina."""
    try:
        return prezzi_in_cache(ticker, inizio, fine)
    except Exception as errore:  # rete assente, ticker sbagliato, ecc.
        st.error(f"Non riesco a scaricare i dati di {ticker}: {errore}")
        st.stop()


def date_periodo(inizio_default=date(2015, 1, 1)):
    col1, col2 = st.columns(2)
    inizio = col1.date_input("Dal", inizio_default)
    fine = col2.date_input("Al", date.today())
    if inizio >= fine:
        st.error("La data di inizio deve essere prima di quella di fine.")
        st.stop()
    return inizio, fine


def cursori_parametri(parametri, prefisso: str) -> dict:
    """Crea un cursore per ogni parametro e restituisce i valori scelti."""
    valori = {}
    for p in parametri:
        tipo = int if p.intero else float
        valori[p.nome] = st.slider(p.etichetta, tipo(p.minimo), tipo(p.massimo), tipo(p.default),
                                   tipo(p.passo), help=p.aiuto or None, key=f"{prefisso}-{p.nome}")
    return valori


def input_costi():
    st.subheader("Costi e capitale")
    capitale = st.number_input("Capitale iniziale (€)", 1000, 1_000_000, 10_000, step=1000)
    commissione = st.number_input("Commissione per operazione (%)", 0.0, 2.0, 0.10, step=0.05) / 100
    slippage = st.number_input("Slippage per operazione (%)", 0.0, 2.0, 0.05, step=0.05) / 100
    return capitale, commissione, slippage


def scheda_spiegazione(nome: str, sp: dict):
    with st.expander(f"📚 Come funziona: {nome}", expanded=False):
        st.markdown(f"**Intuizione.** {sp['intuizione']}")
        st.markdown("**Formula.**")
        st.latex(sp["formula"])
        st.markdown(f"**Quando funziona.** {sp['quando_funziona']}")
        st.markdown(f"**Quando fallisce.** {sp['quando_fallisce']}")


def metriche_principali(risultato, titolo: str):
    """I 4 numeri in alto e la tabella di confronto. Restituisce la tabella."""
    metriche = calcola_metriche(risultato)
    m, bh = metriche["Strategia"], metriche["Compra e tieni"]

    st.subheader(titolo)
    c1, c2, c3, c4 = st.columns(4)
    # Il numero piccolo sotto ogni metrica (delta) è la differenza rispetto al "compra e tieni".
    c1.metric("Rendimento annuo", f"{m['Rendimento annuo (CAGR)']:.1%}",
              f"{m['Rendimento annuo (CAGR)'] - bh['Rendimento annuo (CAGR)']:+.1%} vs compra e tieni")
    c2.metric("Sharpe ratio", f"{m['Sharpe ratio']:.2f}",
              f"{m['Sharpe ratio'] - bh['Sharpe ratio']:+.2f} vs compra e tieni")
    # Per il drawdown "meno negativo" è meglio: un delta positivo è una buona notizia.
    c3.metric("Max drawdown", f"{m['Max drawdown']:.1%}",
              f"{m['Max drawdown'] - bh['Max drawdown']:+.1%} vs compra e tieni")
    c4.metric("Operazioni / costi", f"{len(risultato.operazioni)}",
              f"€ {risultato.costi_totali_pagati:,.0f} di costi", delta_color="off")

    sinistra, destra = st.columns([3, 2])
    with sinistra:
        st.markdown("**Strategia contro compra e tieni**")
        st.dataframe(formatta_metriche(metriche), width="stretch")
    with destra:
        with st.expander("📏 Cosa significano queste metriche?", expanded=False):
            for nome, testo in SPIEGAZIONI.items():
                st.markdown(f"**{nome}.** {testo}")
    return metriche


def capitale_drawdown_operazioni(risultato):
    st.markdown("**Curva del capitale**")
    st.plotly_chart(grafico_capitale(risultato.giornaliero), width="stretch")
    st.markdown("**Drawdown**: quanto eri sotto il massimo precedente, giorno per giorno")
    st.plotly_chart(grafico_drawdown(risultato.giornaliero), width="stretch")
    with st.expander("🔎 Elenco delle operazioni"):
        st.dataframe(risultato.operazioni, width="stretch")
