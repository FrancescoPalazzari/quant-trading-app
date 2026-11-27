"""Il pulsante "🎓 Spiegami questi risultati", uguale in tutte le pagine."""
import hashlib

import pandas as pd
import streamlit as st

from tutor.ai_tutor import TutorErrore, prepara_richiesta, spiega, trova_chiave

ISTRUZIONI_CHIAVE = """**Per attivare il tutor serve una chiave API di Anthropic.**

1. Crea la chiave su [console.anthropic.com](https://console.anthropic.com) (sezione *API Keys*)
   e aggiungi un po' di credito: ogni spiegazione costa circa 1-3 centesimi.
2. Nella cartella del progetto (quella con `app.py`) crea la cartella `.streamlit`
   e dentro un file chiamato `secrets.toml` con questa riga:

   ```toml
   ANTHROPIC_API_KEY = "sk-ant-...la-tua-chiave..."
   ```
3. Riavvia l'app (Ctrl+C nel terminale, poi di nuovo `python -m streamlit run app.py`).

⚠️ La chiave è come una password: non condividerla e non caricarla su GitHub
(il file `secrets.toml` è già escluso dal `.gitignore`)."""


def pulsante_tutor(contesto: dict, metriche: pd.DataFrame | None = None, nome: str = "tutor"):
    """Mostra il pulsante; al clic manda i risultati all'AI e mostra la spiegazione.

    contesto: impostazioni da far conoscere al tutor (titolo, strategia, parametri, costi...)
    metriche: la tabella delle metriche (opzionale)
    nome: serve solo a distinguere più pulsanti nella stessa pagina
    """
    testo = prepara_richiesta(contesto, metriche)
    # Ricordiamo la spiegazione finché i risultati restano gli stessi: cambiando un
    # parametro cambia il testo, quindi cambia la "chiave" e la vecchia spiegazione sparisce.
    memoria = "tutor_" + hashlib.sha256(testo.encode()).hexdigest()[:16]

    st.markdown("#### 🎓 Tutor AI")
    if memoria in st.session_state:
        with st.container(border=True):
            st.markdown(st.session_state[memoria])
    elif st.button("🎓 Spiegami questi risultati", key=f"pulsante_{nome}"):
        chiave = trova_chiave()
        if not chiave:
            st.info(ISTRUZIONI_CHIAVE)
        else:
            try:
                with st.container(border=True), st.spinner("Il tutor sta leggendo i risultati..."):
                    risposta = st.write_stream(spiega(testo, chiave))
                st.session_state[memoria] = risposta
            except TutorErrore as errore:
                st.error(str(errore))
    else:
        st.caption("Il tutor legge la tabella qui sopra e te la spiega in parole semplici. "
                   "Può sbagliare: usalo come un compagno di studio, non come un oracolo.")

    with st.expander("🔍 Cosa viene inviato all'AI?"):
        st.caption("Solo questo testo: niente prezzi grezzi e niente dati personali.")
        st.code(testo, language="markdown")
