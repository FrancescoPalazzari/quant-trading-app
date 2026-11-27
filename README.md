# Laboratorio di trading quantitativo (app didattica)

> ⚠️ **Solo a scopo didattico.** I risultati passati non garantiscono quelli futuri.
> Niente in questo progetto è consulenza finanziaria. Solo backtest e simulazione, niente soldi veri.

## Struttura del progetto

```
quant-trading-app/
├── app.py                  ← l'app Streamlit (il punto di partenza)
├── requirements.txt        ← le librerie da installare
├── data/
│   └── loader.py           ← scarica i prezzi con yfinance
├── strategies/
│   ├── __init__.py         ← elenco delle strategie disponibili
│   ├── base.py             ← regole comuni a tutte le strategie
│   ├── moving_average.py   ← incrocio di medie mobili (trend following)
│   ├── momentum.py         ← momentum
│   ├── rsi.py              ← mean reversion con RSI
│   ├── bollinger.py        ← mean reversion con Bande di Bollinger
│   ├── breakout.py         ← breakout (canale di Donchian)
│   ├── pairs.py            ← pairs trading (cointegrazione)
│   └── ml.py               ← classificatore di machine learning
├── tutor/
│   └── ai_tutor.py         ← il tutor AI: invia i risultati a Claude e riceve la spiegazione
├── backtester/
│   ├── engine.py           ← il motore che simula la strategia (con costi)
│   ├── metrics.py          ← rendimento annuo, volatilità, Sharpe, drawdown, win rate
│   ├── pairs_engine.py     ← backtest a due titoli (long/short)
│   └── validation.py       ← in/out-of-sample, strategie casuali, walk-forward
├── ui/
│   ├── pagina_strategie.py ← pagina: una strategia su un titolo
│   ├── pagina_pairs.py     ← pagina: pairs trading
│   ├── pagina_ml.py        ← pagina: machine learning
│   ├── pagina_errori.py    ← pagina: errori comuni (overfitting, look-ahead...)
│   ├── tutor.py            ← il pulsante "🎓 Spiegami questi risultati"
│   ├── common.py           ← pezzi in comune tra le pagine
│   ├── disclaimer.py       ← l'avviso didattico
│   ├── charts.py           ← i grafici plotly
│   └── metrics_table.py    ← la tabella delle metriche
└── tests/                  ← i test automatici
```

## Installazione (Windows, una volta sola)

Apri la cartella in VS Code (`File > Apri cartella...`), poi apri il terminale
(`Terminale > Nuovo terminale`) e scrivi, una riga alla volta:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

1. La prima riga crea un **ambiente virtuale**: una "scatola" con le librerie di questo
   progetto, separata dal resto del computer.
2. La seconda lo **attiva**. Vedrai `(.venv)` all'inizio della riga del terminale.
   Se PowerShell dice che l'esecuzione di script è disabilitata, esegui prima
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` e rispondi `S`.
3. La terza installa le librerie. Usiamo `python -m pip` (e non `pip` da solo) perché
   su alcuni PC Windows i piccoli programmi `pip.exe`, `streamlit.exe` ecc. vengono
   bloccati da Smart App Control. Passando da `python -m ...` il problema sparisce.

## Uso quotidiano

```powershell
.venv\Scripts\Activate.ps1     # ogni volta che apri un nuovo terminale
python -m pytest               # lancia i test: devono essere tutti verdi
python -m streamlit run app.py # apre l'app nel browser
```

Per fermare l'app: `Ctrl + C` nel terminale.

## Tutor AI (facoltativo)

Sotto i risultati di ogni pagina c'è il pulsante **🎓 Spiegami questi risultati**: invia la
tabella delle metriche e le impostazioni a Claude (Anthropic), che le spiega in italiano.
Funziona anche senza: finché non c'è una chiave, il pulsante mostra solo le istruzioni.

1. Crea una chiave API su [console.anthropic.com](https://console.anthropic.com) e aggiungi
   un po' di credito (ogni spiegazione costa circa 1-3 centesimi).
2. Nella cartella del progetto crea `.streamlit/secrets.toml` con la riga:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
3. Riavvia l'app.

⚠️ La chiave è come una password: `secrets.toml` è escluso dal `.gitignore`, quindi non
finirà mai su GitHub. Non incollarla in nessun file del codice.

