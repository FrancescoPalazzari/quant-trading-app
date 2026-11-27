"""Pagina 4: gli errori comuni, con esempi pratici e interattivi."""
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtester import run_backtest
from backtester.metrics import calcola_metriche, periodi_per_anno, sharpe_ratio
from backtester.validation import (GRIGLIA_MEDIE, in_vs_out, portafoglio_equipesato,
                                   strategie_casuali_in_vs_out, walk_forward)
from strategies import STRATEGIE
from strategies.moving_average import MovingAverageCrossover
from ui.common import date_periodo, input_costi, prezzi_in_cache, scarica_o_ferma
from ui.metrics_table import formatta_metriche
from ui.tutor import pulsante_tutor

LAYOUT = dict(hovermode="x unified", legend=dict(orientation="h", y=1.1),
              margin=dict(l=10, r=10, t=40, b=10))


def _sharpe_bh(prezzi):
    r = prezzi.pct_change().fillna(0)
    return sharpe_ratio(r, periodi_per_anno(prezzi.index))


def pagina():
    with st.sidebar:
        st.header("Impostazioni")
        ticker = st.text_input("Titolo per gli esempi", "SPY").strip().upper()
        inizio, fine = date_periodo(date(2005, 1, 1))
        quota_in = st.slider("Quota 'in-sample' (%)", 30, 80, 60, 5,
                             help="La prima parte della storia, usata per scegliere. Il resto è 'out-of-sample'.")
        _, commissione, slippage = input_costi()

    st.markdown(
        "Un backtest è come un esperimento scientifico: è facilissimo ottenere il risultato che "
        "*speri* invece di quello *vero*. In ogni scheda qui sotto trovi un errore classico, "
        "riprodotto con dati reali, così puoi vederlo con i tuoi occhi."
    )
    prezzi = scarica_o_ferma(ticker, inizio, fine)
    if len(prezzi) < 800:
        st.error("Servono almeno ~3 anni di dati per questi esempi: allarga il periodo.")
        st.stop()

    schede = st.tabs(["1 · Overfitting", "2 · Fortuna (strategie casuali)", "3 · Look-ahead bias",
                      "4 · Survivorship bias", "5 · Walk-forward"])
    with schede[0]:
        _overfitting(prezzi, quota_in, commissione, slippage)
    with schede[1]:
        _casuali(prezzi, quota_in, commissione, slippage)
    with schede[2]:
        _look_ahead(prezzi, commissione, slippage)
    with schede[3]:
        _survivorship(inizio, fine)
    with schede[4]:
        _walk_forward(prezzi, commissione, slippage)


# --------------------------------------------------------------------------- 1
@st.cache_data(show_spinner="Provo tutte le combinazioni di parametri...")
def _calcola_in_vs_out(prezzi, quota_in, commissione, slippage):
    return in_vs_out(prezzi, MovingAverageCrossover, GRIGLIA_MEDIE, quota_in, commissione, slippage)


def _overfitting(prezzi, quota_in, commissione, slippage):
    st.subheader("Overfitting: il vestito su misura per il passato")
    st.markdown(
        f"Proviamo **{len(GRIGLIA_MEDIE)} combinazioni** di medie mobili sulla parte *in-sample* e "
        "scegliamo quella con lo Sharpe migliore, come farebbe chiunque. Poi guardiamo come va "
        "sulla parte *out-of-sample*, che non abbiamo usato per scegliere."
    )
    tab, taglio = _calcola_in_vs_out(prezzi, quota_in, commissione, slippage)
    migliore = tab.loc[tab["sharpe_in"].idxmax()]
    bh_out = _sharpe_bh(prezzi[prezzi.index >= taglio])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Parametri 'migliori'", f"{int(migliore.finestra_breve)} / {int(migliore.finestra_lunga)}")
    c2.metric("Sharpe in-sample", f"{migliore.sharpe_in:.2f}")
    c3.metric("Sharpe out-of-sample", f"{migliore.sharpe_out:.2f}",
              f"{migliore.sharpe_out - migliore.sharpe_in:+.2f}")
    c4.metric("Compra e tieni (out-of-sample)", f"{bh_out:.2f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tab["sharpe_in"], y=tab["sharpe_out"], mode="markers", name="Una combinazione",
        text=[f"{int(b)}/{int(l)}" for b, l in zip(tab.finestra_breve, tab.finestra_lunga)],
        hovertemplate="medie %{text}<br>in: %{x:.2f}<br>out: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[migliore.sharpe_in], y=[migliore.sharpe_out], mode="markers",
                             name="La 'migliore' in-sample", marker=dict(size=16, color="red", symbol="star")))
    lim = [min(tab.sharpe_in.min(), tab.sharpe_out.min()) - 0.1, max(tab.sharpe_in.max(), tab.sharpe_out.max()) + 0.1]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Se il futuro fosse uguale al passato",
                             line=dict(dash="dot", color="#999")))
    fig.update_layout(height=430, xaxis_title="Sharpe IN-sample (passato)",
                      yaxis_title="Sharpe OUT-of-sample (futuro)", **{**LAYOUT, "hovermode": "closest"})
    st.plotly_chart(fig, width="stretch")
    st.info(
        "**Cosa notare.** Se il passato prevedesse il futuro, i punti starebbero sulla linea "
        "tratteggiata. Di solito invece sono sparsi e stanno **sotto**: le combinazioni migliori "
        "nel passato non sono quasi mai le migliori nel futuro. Più parametri provi, più la "
        "'migliore' è solo quella che si è adattata meglio al rumore del passato."
    )


# --------------------------------------------------------------------------- 2
@st.cache_data(show_spinner="Lancio 100 strategie a caso...")
def _calcola_casuali(prezzi, quota_in, commissione, slippage, seme):
    return strategie_casuali_in_vs_out(prezzi, 100, quota_in, commissione, slippage, seme)


def _casuali(prezzi, quota_in, commissione, slippage):
    st.subheader("Fortuna: 100 scimmie che lanciano freccette")
    st.markdown(
        "Creiamo **100 strategie completamente casuali**: entrano ed escono dal mercato tirando "
        "una moneta. Non c'è nessuna logica. Eppure, se scegli la migliore delle 100, sembrerà "
        "un genio. Vediamo cosa succede quando la provi sul futuro."
    )
    seme = st.number_input("Seme casuale (cambialo per un altro 'lancio')", 0, 9999, 0)
    tab, _ = _calcola_casuali(prezzi, quota_in, commissione, slippage, seme)
    migliore = tab.loc[tab["sharpe_in"].idxmax()]

    c1, c2, c3 = st.columns(3)
    c1.metric("Sharpe della 'migliore' in-sample", f"{migliore.sharpe_in:.2f}")
    c2.metric("La stessa, out-of-sample", f"{migliore.sharpe_out:.2f}",
              f"{migliore.sharpe_out - migliore.sharpe_in:+.2f}")
    c3.metric("Media di tutte le 100, out-of-sample", f"{tab.sharpe_out.mean():.2f}")

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=tab["sharpe_in"], name="In-sample", opacity=0.6, nbinsx=25))
    fig.add_trace(go.Histogram(x=tab["sharpe_out"], name="Out-of-sample", opacity=0.6, nbinsx=25))
    fig.add_vline(x=migliore.sharpe_in, line_dash="dot", line_color="red",
                  annotation_text="la 'migliore'")
    fig.update_layout(barmode="overlay", height=380, xaxis_title="Sharpe ratio",
                      yaxis_title="Numero di strategie", **LAYOUT)
    st.plotly_chart(fig, width="stretch")
    st.info(
        "**Cosa notare.** Anche tirando a caso, qualche strategia ha uno Sharpe in-sample "
        "bellissimo. Fuori campione torna nel mucchio. Morale: quando leggi di una strategia "
        "'eccezionale', chiediti **quante altre ne sono state provate e scartate** prima di trovarla."
    )


# --------------------------------------------------------------------------- 3
def _look_ahead(prezzi, commissione, slippage):
    st.subheader("Look-ahead bias: sbirciare il futuro senza accorgersene")
    st.markdown(
        "Nel nostro backtester il segnale calcolato alla chiusura di oggi viene eseguito **da "
        "domani**. Qui lo eseguiamo invece **oggi stesso**: è come decidere di comprare stamattina "
        "sapendo già il prezzo di chiusura di stasera. Un errore di **una sola riga** di codice "
        "(`shift(1)`)."
    )
    VEGGENTE = "🔮 Il veggente (compra se il prezzo di oggi sale)"
    scelta = st.selectbox("Strategia", [VEGGENTE] + list(STRATEGIE))
    if scelta == VEGGENTE:
        segnale = (prezzi.pct_change() > 0).astype(int)
    else:
        Strategia = STRATEGIE[scelta]
        segnale = Strategia(**Strategia.valori_default()).genera_segnali(prezzi)

    onesto = run_backtest(prezzi, segnale, 10_000, commissione, slippage)
    barato = run_backtest(prezzi, segnale, 10_000, commissione, slippage, con_look_ahead=True)
    m_on, m_ba = calcola_metriche(onesto)["Strategia"], calcola_metriche(barato)["Strategia"]

    c1, c2 = st.columns(2)
    c1.metric("Sharpe ONESTO (esecuzione il giorno dopo)", f"{m_on['Sharpe ratio']:.2f}")
    c2.metric("Sharpe con LOOK-AHEAD", f"{m_ba['Sharpe ratio']:.2f}",
              f"{m_ba['Sharpe ratio'] - m_on['Sharpe ratio']:+.2f}", delta_color="off")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=onesto.giornaliero.index, y=onesto.giornaliero["capitale"], name="Onesto"))
    fig.add_trace(go.Scatter(x=barato.giornaliero.index, y=barato.giornaliero["capitale"],
                             name="Con look-ahead", line=dict(dash="dash", color="red")))
    fig.update_layout(height=380, yaxis_type="log", yaxis_title="Capitale (scala logaritmica)", **LAYOUT)
    st.plotly_chart(fig, width="stretch")
    st.info(
        "**Cosa notare.** Con il 'veggente' il backtest barato diventa una macchina da soldi "
        "irreale, quello onesto no. Con le strategie vere la differenza è più piccola, ma c'è, "
        "ed è il tipo di errore che rende 'magica' una strategia mediocre. Altre forme di "
        "look-ahead: usare dati pubblicati dopo (es. bilanci), o stimare parametri su tutta la "
        "storia, come avremmo fatto nel pairs trading senza il periodo di formazione."
    )


# --------------------------------------------------------------------------- 4
def _survivorship(inizio, fine):
    st.subheader("Survivorship bias: guardare solo i sopravvissuti")
    st.markdown(
        "Immagina di testare la strategia *'compro le grandi aziende tecnologiche'* partendo da "
        "anni fa. Quali scegli? Istintivamente quelle **grandi oggi**. Ma anni fa non potevi sapere "
        "che sarebbero diventate le vincitrici: stai usando il futuro per scegliere i titoli."
    )
    col1, col2 = st.columns([3, 1])
    elenco = col1.text_input("I 'vincitori di oggi'", "AAPL, MSFT, NVDA, AMZN, GOOGL, META")
    confronto = col2.text_input("Confronto con", "SPY").strip().upper()
    tickers = [t.strip().upper() for t in elenco.split(",") if t.strip()]
    if not tickers:
        return  # (non st.stop(): fermerebbe anche le schede successive)

    prezzi = {}
    for t in tickers + [confronto]:
        try:
            prezzi[t] = prezzi_in_cache(t, inizio, fine)
        except Exception:
            st.warning(f"Non riesco a scaricare {t}: lo salto.")
    vincitori = [t for t in tickers if t in prezzi]
    if not vincitori or confronto not in prezzi:
        return
    tabella = pd.DataFrame(prezzi).dropna()
    st.caption(f"Il confronto parte dal {tabella.index[0]:%d/%m/%Y}: il primo giorno in cui esistono "
               "i prezzi di tutti i titoli (es. META è quotata solo dal 2012).")
    port = portafoglio_equipesato(tabella[vincitori])
    bench = tabella[confronto] / tabella[confronto].iloc[0] * 10_000

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=port.index, y=port, name="Portafoglio dei 'vincitori di oggi'"))
    fig.add_trace(go.Scatter(x=bench.index, y=bench, name=confronto, line=dict(dash="dash")))
    fig.update_layout(height=380, yaxis_type="log", yaxis_title="Capitale (scala log.)", **LAYOUT)
    st.plotly_chart(fig, width="stretch")
    st.info(
        "**Cosa notare.** Il portafoglio dei vincitori stravince, ma è un'illusione: li hai scelti "
        "*sapendo* come è andata. Chi nel 2000 avesse scelto i 'giganti' di allora avrebbe messo "
        "dentro ad esempio General Electric (allora tra le aziende più grandi del mondo), Nokia "
        "(regina dei telefoni) o Lehman Brothers (fallita nel 2008). \n\n"
        "**Attenzione anche ai dati:** Yahoo Finance spesso non ha più i titoli delle aziende "
        "fallite o comprate. Quindi anche un backtest 'su tutto il mercato' fatto con questi dati "
        "contiene un po' di survivorship bias."
    )


# --------------------------------------------------------------------------- 5
@st.cache_data(show_spinner="Eseguo il walk-forward (può volerci qualche secondo)...")
def _calcola_wf(prezzi, anni_training, commissione, slippage):
    return walk_forward(prezzi, MovingAverageCrossover, GRIGLIA_MEDIE, anni_training, 1, commissione, slippage)


def _walk_forward(prezzi, commissione, slippage):
    st.subheader("Walk-forward: l'ottimizzazione onesta")
    st.markdown(
        "Come si sceglie un parametro **senza** barare? Si simula quello che avresti fatto davvero: "
        "ogni anno guardi **solo il passato** (es. gli ultimi 3 anni), scegli le medie mobili "
        "migliori e le usi per l'anno successivo. Poi avanzi di un anno e ripeti."
    )
    anni_training = st.slider("Anni di storia usati per scegliere", 1, 6, 3)
    try:
        ris_wf, finestre = _calcola_wf(prezzi, anni_training, commissione, slippage)
    except ValueError as errore:
        st.error(str(errore))
        return

    periodo = ris_wf.giornaliero.index
    p = prezzi.loc[periodo[0]:]
    # Il "senno di poi": la combinazione migliore su TUTTO il periodo (scelta guardando il futuro).
    tab_tutto, _ = in_vs_out(p, MovingAverageCrossover, GRIGLIA_MEDIE, 99, commissione, slippage)
    migliore = tab_tutto.loc[tab_tutto["sharpe_in"].idxmax()]
    params = {"finestra_breve": int(migliore.finestra_breve), "finestra_lunga": int(migliore.finestra_lunga)}
    senno = run_backtest(p, MovingAverageCrossover(**params).genera_segnali(prezzi).loc[p.index],
                         10_000, commissione, slippage)

    metriche = calcola_metriche(ris_wf)
    metriche.columns = ["Walk-forward (onesto)", "Compra e tieni"]
    metriche.insert(1, f"Senno di poi ({params['finestra_breve']}/{params['finestra_lunga']})",
                    calcola_metriche(senno)["Strategia"])
    st.dataframe(formatta_metriche(metriche), width="stretch")

    g = ris_wf.giornaliero
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.index, y=g["capitale"], name="Walk-forward (onesto)"))
    fig.add_trace(go.Scatter(x=senno.giornaliero.index, y=senno.giornaliero["capitale"],
                             name="Senno di poi (barando)", line=dict(dash="dot", color="red")))
    fig.add_trace(go.Scatter(x=g.index, y=g["capitale_compra_e_tieni"], name="Compra e tieni",
                             line=dict(dash="dash", color="gray")))
    fig.update_layout(height=380, yaxis_title="Capitale", **LAYOUT)
    st.plotly_chart(fig, width="stretch")

    with st.expander("📅 Quali parametri ha scelto ogni anno?"):
        st.dataframe(finestre, width="stretch", hide_index=True)
    st.info(
        "**Cosa notare.** 1) La linea rossa (parametri scelti conoscendo tutto il periodo) è quasi "
        "sempre la più bella: è quella che vedi nei 'backtest miracolosi'. 2) Il walk-forward è ciò "
        "che avresti ottenuto davvero. 3) Guarda la tabella degli anni: se i parametri 'migliori' "
        "cambiano continuamente, la strategia non ha una regola stabile, sta inseguendo il rumore."
    )

    scelti = finestre[["finestra_breve", "finestra_lunga"]].astype(str).agg("/".join, axis=1)
    pulsante_tutor({
        "Pagina": "Errori comuni - Walk-forward (incrocio di medie mobili)",
        "Titolo": prezzi.name or "?",
        "Periodo dei risultati": f"{periodo[0]:%d/%m/%Y} - {periodo[-1]:%d/%m/%Y}",
        "Metodo": f"ogni anno sceglie le medie con lo Sharpe migliore negli ultimi {anni_training} anni "
                  "e le usa per l'anno successivo",
        "Parametri scelti anno per anno (breve/lunga)": ", ".join(scelti),
        "Senno di poi": "parametri migliori su tutto il periodo, scelti conoscendo il futuro (barando)",
        "Costi per operazione": f"commissione {commissione:.2%}, slippage {slippage:.2%}",
    }, metriche, nome="walk_forward")
