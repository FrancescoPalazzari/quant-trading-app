"""Il tutor AI: manda i risultati di un backtest a Claude e riceve una spiegazione in italiano.

COME FUNZIONA (in 3 passi)
    1. prepara_richiesta() trasforma i risultati (tabella delle metriche + impostazioni)
       in un testo semplice. È TUTTO quello che l'AI vede: niente prezzi grezzi, niente
       dati personali.
    2. spiega() invia il testo all'API di Anthropic e riceve la risposta "a pezzi"
       (streaming), così la spiegazione compare parola per parola come in una chat.
    3. La pagina mostra la risposta (vedi ui/tutor.py).

LA CHIAVE API
    Serve una chiave di Anthropic (console.anthropic.com). Si paga a consumo: una
    spiegazione costa circa 1-3 centesimi. La chiave si mette nel file
    .streamlit/secrets.toml (che NON va mai su GitHub: è già nel .gitignore):
        ANTHROPIC_API_KEY = "sk-ant-..."
    In alternativa può stare nella variabile d'ambiente ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import os
from collections.abc import Iterator

import pandas as pd

MODELLO = "claude-opus-5-5"

# Le "istruzioni di sistema": dicono all'AI CHE RUOLO deve avere. Prova a modificarle!
ISTRUZIONI = """Sei un tutor paziente che insegna il trading quantitativo a un principiante \
italiano. Ricevi i risultati di un backtest fatti con un'app didattica (solo simulazioni, \
niente soldi veri) e li spieghi in italiano semplice, come a uno studente curioso che non \
conosce il gergo finanziario.

Struttura la risposta così, con titoletti brevi:
1. **In due parole**: cosa è successo, in una o due frasi.
2. **I numeri importanti**: spiega solo le 3-4 metriche più significative in questo caso \
(per esempio Sharpe, max drawdown, rendimento annuo, confronto con compra e tieni), dicendo \
cosa significano QUI, con i numeri veri.
3. **Attenzione a...**: i possibili tranelli in questi risultati (overfitting, troppe poche \
operazioni, periodo breve, costi, rischio diverso da compra e tieni, fortuna, look-ahead, \
survivorship...). Solo quelli pertinenti.
4. **Prova tu**: un esperimento concreto da fare nell'app per capire meglio.

Regole:
- Massimo 350 parole. Frasi brevi. Spiega ogni termine tecnico la prima volta che lo usi.
- Non dare MAI consigli di investimento e non dire di comprare o vendere nulla: ricorda, se \
serve, che i risultati passati non garantiscono quelli futuri.
- Se i dati che ricevi non bastano per una conclusione, dillo invece di inventare."""


class TutorErrore(Exception):
    """Un problema con il tutor, con un messaggio già pronto da mostrare a Francesco."""


def prepara_richiesta(contesto: dict, metriche: pd.DataFrame | None = None) -> str:
    """Trasforma impostazioni + metriche in un testo leggibile (per l'AI e per noi)."""
    righe = ["## Impostazioni e contesto"]
    righe += [f"- {chiave}: {valore}" for chiave, valore in contesto.items()]
    if metriche is not None:
        righe += ["", "## Metriche", _tabella_testo(metriche)]
    return "\n".join(righe)


def _tabella_testo(metriche: pd.DataFrame) -> str:
    """La tabella delle metriche come testo, con percentuali leggibili."""
    def formatta(nome_riga, valore):
        if pd.isna(valore):
            return "n/d"
        if nome_riga == "Sharpe ratio":
            return f"{valore:.2f}"
        return f"{valore:.1%}"

    intestazione = "| Metrica | " + " | ".join(metriche.columns) + " |"
    separatore = "|---" * (len(metriche.columns) + 1) + "|"
    corpo = [f"| {riga} | " + " | ".join(formatta(riga, v) for v in metriche.loc[riga]) + " |"
             for riga in metriche.index]
    return "\n".join([intestazione, separatore, *corpo])


def trova_chiave() -> str | None:
    """Cerca la chiave API: prima in .streamlit/secrets.toml, poi nelle variabili d'ambiente."""
    try:
        import streamlit as st
        chiave = st.secrets.get("ANTHROPIC_API_KEY")
        if chiave:
            return str(chiave)
    except Exception:  # nessun file secrets.toml: va bene, proviamo l'ambiente
        pass
    return os.environ.get("ANTHROPIC_API_KEY") or None


def spiega(testo: str, api_key: str, client=None) -> Iterator[str]:
    """Chiede la spiegazione all'AI e la restituisce un pezzo alla volta.

    client: si può passare un client finto nei test, così non spendiamo soldi.
    """
    import anthropic

    client = client or anthropic.Anthropic(api_key=api_key)
    try:
        with client.beta.messages.stream(
            model=MODELLO,
            max_tokens=16000,
            system=ISTRUZIONI,
            messages=[{"role": "user", "content": "Spiegami questi risultati:\n\n" + testo}],
            output_config={"effort": "medium"},
            # Se il modello principale rifiuta la richiesta, l'API riprova con un altro modello.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            yield from stream.text_stream
            finale = stream.get_final_message()
    except anthropic.AuthenticationError:
        raise TutorErrore("La chiave API non è valida: controlla di averla copiata tutta, "
                          "senza spazi, in .streamlit/secrets.toml.") from None
    except anthropic.PermissionDeniedError:
        raise TutorErrore("La chiave API non ha i permessi necessari (o il credito è finito): "
                          "controlla su console.anthropic.com.") from None
    except anthropic.RateLimitError:
        raise TutorErrore("Troppe richieste in poco tempo: aspetta un minuto e riprova.") from None
    except anthropic.APIStatusError as e:
        raise TutorErrore(f"Il servizio ha risposto con un errore ({e.status_code}). "
                          "Riprova tra poco.") from None
    except anthropic.APIConnectionError:
        raise TutorErrore("Non riesco a collegarmi al servizio: controlla la connessione "
                          "a internet.") from None

    if finale.stop_reason == "refusal":
        yield "\n\n_Il tutor non ha potuto rispondere a questa richiesta._"
    elif finale.stop_reason == "max_tokens":
        yield "\n\n_(La spiegazione è stata interrotta perché troppo lunga.)_"
