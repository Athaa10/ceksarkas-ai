import html
import streamlit as st
import pandas as pd
import requests
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from deep_translator import GoogleTranslator, MyMemoryTranslator

st.set_page_config(
    page_title="Cek Sarkas AI",
    page_icon="🔍",
    layout="centered"
)

# --- CUSTOM STYLING ---
st.markdown(
    """
    <style>
    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 60%, #1e1b4b 100%);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.25);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        background: linear-gradient(90deg, #f8fafc, #93c5fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.95rem;
        margin: 0 0 0.9rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .badge {
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid rgba(96, 165, 250, 0.35);
        color: #bfdbfe;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Card hasil deteksi */
    .result-card {
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin: 0.75rem 0 1rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .result-sarcasm {
        background: linear-gradient(135deg, rgba(153, 27, 27, 0.35), rgba(69, 10, 10, 0.45));
        border-color: rgba(248, 113, 113, 0.45);
    }
    .result-normal {
        background: linear-gradient(135deg, rgba(22, 101, 52, 0.35), rgba(5, 46, 22, 0.45));
        border-color: rgba(74, 222, 128, 0.45);
    }
    .result-label {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        color: #f8fafc;
    }
    .result-meta {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin: 0;
    }

    /* Card Sentiment-Flip */
    .flip-card {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-top: 0.75rem;
    }
    .flip-flow {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        margin: 0.6rem 0 0.75rem 0;
    }
    .flip-box {
        flex: 1;
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        text-align: center;
    }
    .flip-box-title {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .flip-box-val {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .flip-box-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 0.15rem;
    }
    .flip-arrow {
        font-size: 1.4rem;
        color: #60a5fa;
        font-weight: 700;
    }

    /* Box status terjemahan */
    .trans-box {
        background: rgba(30, 58, 138, 0.22);
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.6rem 0 0.8rem 0;
        color: #dbeafe;
        font-size: 0.92rem;
    }

    /* Metric card polish */
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.75rem 1rem;
    }

    /* Warna biru khusus untuk card contoh yang aktif (beda dari tombol Analisis merah) */
    div[data-testid="stHorizontalBlock"] button[kind="primary"],
    div[data-testid="stColumn"] button[kind="primary"] {
        background-color: #2563eb !important;
        border-color: #3b82f6 !important;
        color: #ffffff !important;
    }
    div[data-testid="stHorizontalBlock"] button[kind="primary"]:hover,
    div[data-testid="stColumn"] button[kind="primary"]:hover {
        background-color: #1d4ed8 !important;
        border-color: #2563eb !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SARCASM_MODEL_ID = "kentzieatata/ceksarkas-roberta"
SENTIMENT_MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"

@st.cache_resource
def load_models():
    sarkas_tok = AutoTokenizer.from_pretrained(SARCASM_MODEL_ID)
    sarkas_mod = AutoModelForSequenceClassification.from_pretrained(SARCASM_MODEL_ID)
    sarkas_mod.eval()

    sent_tok = AutoTokenizer.from_pretrained(SENTIMENT_MODEL_ID)
    sent_mod = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_ID)
    sent_mod.eval()

    return sarkas_tok, sarkas_mod, sent_tok, sent_mod

@st.cache_data(ttl=3600, show_spinner=False)
def translate_to_en(text: str):
    """Menerjemahkan ID -> EN dengan 3 jalur cadangan otomatis agar tahan rate-limit server."""
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "id", "tl": "en", "dt": "t", "q": text},
            timeout=8,
        )
        if resp.status_code == 200:
            data = resp.json()
            translated = "".join(part[0] for part in data[0] if part[0]).strip()
            if translated:
                return translated, None
    except Exception:
        pass

    try:
        translated = MyMemoryTranslator(source="id-ID", target="en-GB").translate(text)
        if translated and translated.strip() and "MYMEMORY WARNING" not in translated.upper():
            return translated.strip(), None
    except Exception:
        pass

    try:
        translated = GoogleTranslator(source="id", target="en").translate(text)
        if translated and translated.strip():
            return translated.strip(), None
    except Exception:
        pass

    return None, "Semua layanan terjemahan sedang sibuk. Coba lagi sebentar atau gunakan input Bahasa Inggris."

def analyze_text(text_en: str, sarkas_tok, sarkas_mod, sent_tok, sent_mod, lang: str = "id"):
    # 1. Prediksi Sarkasme
    s_inputs = sarkas_tok(
        text_en, return_tensors="pt", truncation=True, max_length=96, padding=True
    )
    with torch.no_grad():
        s_probs = torch.softmax(sarkas_mod(**s_inputs).logits, dim=-1)[0]

    prob_non_sarkas = float(s_probs[0]) * 100
    prob_sarkas = float(s_probs[1]) * 100
    is_sarcastic = prob_sarkas >= prob_non_sarkas
    sarkas_conf = max(prob_sarkas, prob_non_sarkas)

    # 2. Prediksi Sentimen Permukaan
    sent_inputs = sent_tok(
        text_en, return_tensors="pt", truncation=True, max_length=128, padding=True
    )
    with torch.no_grad():
        sent_probs = torch.softmax(sent_mod(**sent_inputs).logits, dim=-1)[0]

    id2label = sent_mod.config.id2label
    top_idx = int(torch.argmax(sent_probs))
    raw_sent = str(id2label[top_idx]).lower()
    sent_conf = float(sent_probs[top_idx]) * 100

    # 3. Format Output Sesuai Bahasa (ID / EN)
    if lang == "en":
        sarkas_label = "Sarcasm" if is_sarcastic else "Non-Sarcasm"
        label_map = {"positive": "Positive", "neutral": "Neutral", "negative": "Negative"}
        surface_sentiment = label_map.get(raw_sent, "Neutral")

        if is_sarcastic:
            if surface_sentiment == "Positive":
                true_sentiment = "Negative (Flipped by Sarcasm)"
                true_short = "Negative"
                flip_note = "The sentence sounds positive literally, but sarcasm flips its true intent to **Negative / Ironic**."
            elif surface_sentiment == "Neutral":
                true_sentiment = "Negative (Subtle Irony)"
                true_short = "Negative"
                flip_note = "The sentence appears neutral on the surface, but carries an **implicit sarcastic critique**."
            else:
                true_sentiment = "Negative (Sharp Sarcasm)"
                true_short = "Negative"
                flip_note = "The sentence is already negative and further intensified by sarcasm."
        else:
            true_sentiment = f"{surface_sentiment} (Unchanged / Literal)"
            true_short = surface_sentiment
            flip_note = "No sarcasm detected, so the true sentiment **matches** the literal meaning."
    else:
        sarkas_label = "Sarkasme" if is_sarcastic else "Non-Sarkasme"
        label_map = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
        surface_sentiment = label_map.get(raw_sent, "Netral")

        if is_sarcastic:
            if surface_sentiment == "Positif":
                true_sentiment = "Negatif (Terbalik oleh Sarkasme)"
                true_short = "Negatif"
                flip_note = "Kalimat terdengar memuji secara literal, tetapi karena terdeteksi sarkasme, maksud sebenarnya adalah **Negatif / Sindiran**."
            elif surface_sentiment == "Netral":
                true_sentiment = "Negatif (Sindiran Halus)"
                true_short = "Negatif"
                flip_note = "Kalimat terdengar datar/netral secara literal, tetapi mengandung **sindiran implisit**."
            else:
                true_sentiment = "Negatif (Kritik / Sarkasme Tajam)"
                true_short = "Negatif"
                flip_note = "Kalimat sudah bernada negatif dan diperkuat oleh gaya bahasa sarkasme."
        else:
            true_sentiment = f"{surface_sentiment} (Tetap / Jujur)"
            true_short = surface_sentiment
            flip_note = "Tidak terdeteksi sarkasme, sehingga sentimen sebenarnya **sama** dengan makna literal kalimat."

    return {
        "sarkas_label": sarkas_label,
        "is_sarcastic": is_sarcastic,
        "sarkas_conf": sarkas_conf,
        "prob_sarkas": prob_sarkas,
        "prob_non_sarkas": prob_non_sarkas,
        "surface_sentiment": surface_sentiment,
        "sent_conf": sent_conf,
        "true_sentiment": true_sentiment,
        "true_short": true_short,
        "flip_note": flip_note,
    }

# --- SIDEBAR ---
with st.sidebar:
    st.header("📌 Info Proyek")
    st.markdown(
        """
        **Cek Sarkas AI** mendeteksi kalimat sarkasme sekaligus melakukan **Sentiment-Flip**
        untuk mengungkap maksud sebenarnya di balik pujian palsu atau sindiran.

        **Alur Sistem:**
        1. Input Teks (ID / EN)
        2. Auto-Translate (ID → EN)
        3. Deteksi Sarkasme (`RoBERTa-base` *Fine-Tuned*)
        4. Analisis Sentimen Permukaan (`Twitter-RoBERTa`)
        5. *Sentiment-Flip Engine*
        """
    )
    st.divider()
    st.subheader("📊 Perbandingan 3 Model (Test Set)")
    perf_df = pd.DataFrame({
        "Model": ["Baseline (SVM)", "DistilBERT", "RoBERTa-base"],
        "Accuracy": ["73.28%", "81.98%", "84.69%"],
        "Macro F1": ["73.28%", "81.97%", "84.67%"],
    })
    st.dataframe(perf_df, hide_index=True, use_container_width=True)
    st.caption("🤗 Model Hub: `kentzieatata/ceksarkas-roberta`")

# --- HERO HEADER ---
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🔍 Cek Sarkas AI</div>
        <div class="hero-sub">
            Deteksi Sarkasme &amp; <strong>Sentiment-Flip</strong> untuk mengungkap makna asli di balik sindiran atau pujian palsu.
        </div>
        <div class="badge-row">
            <span class="badge">RoBERTa-base Fine-Tuned</span>
            <span class="badge">Test Accuracy: 84.69%</span>
            <span class="badge">ID &amp; EN Support</span>
            <span class="badge">Single &amp; Batch CSV</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["🔎 Analisis Tunggal", "📋 Analisis Massal (Batch)"])

# ================= TAB 1: ANALISIS TUNGGAL =================
with tab1:
    bahasa = st.radio(
        "Pilih bahasa input:",
        ["Bahasa Indonesia (Auto-Translate ke Inggris)", "Bahasa Inggris (Langsung ke Model)"],
        horizontal=True
    )
    is_id_single = bahasa.startswith("Bahasa Indonesia")

    st.write("**Coba contoh cepat:**")
    if "input_text" not in st.session_state:
        st.session_state.input_text = ""
    if "selected_example" not in st.session_state:
        st.session_state.selected_example = None
    if st.session_state.get("last_lang") != bahasa:
        st.session_state.last_lang = bahasa
        st.session_state.selected_example = None

    def pilih_contoh(ex_id, teks):
        st.session_state.selected_example = ex_id
        st.session_state.input_text = teks

    if is_id_single:
        ex1_label = "Contoh Kalimat 1 (ID)"
        ex1_text = "Wah keren banget ya, macet 3 jam di jalan bikin hari ini makin indah."
        ex2_label = "Contoh Kalimat 2 (ID)"
        ex2_text = "Rapat evaluasi proyek akan dilaksanakan besok pagi pukul sembilan di ruang kelas."
    else:
        ex1_label = "Example Sentence 1 (EN)"
        ex1_text = "Oh wonderful, another 3-hour meeting that could have been an email."
        ex2_label = "Example Sentence 2 (EN)"
        ex2_text = "The project evaluation meeting will be held tomorrow morning at nine in the main room."

    c_ex1, c_ex2 = st.columns(2)
    is_ex1 = st.session_state.selected_example == "ex1"
    is_ex2 = st.session_state.selected_example == "ex2"

    c_ex1.button(
        f"✓ {ex1_label}" if is_ex1 else ex1_label,
        type="primary" if is_ex1 else "secondary",
        use_container_width=True,
        on_click=pilih_contoh,
        args=("ex1", ex1_text),
    )
    c_ex2.button(
        f"✓ {ex2_label}" if is_ex2 else ex2_label,
        type="primary" if is_ex2 else "secondary",
        use_container_width=True,
        on_click=pilih_contoh,
        args=("ex2", ex2_text),
    )

    user_text = st.text_area(
        "Masukkan kalimat yang ingin dianalisis:" if is_id_single else "Enter a sentence to analyze:",
        key="input_text",
        height=110,
        placeholder="Ketik kalimat di sini..." if is_id_single else "Type your sentence here..."
    )

    if st.button("Analisis Kalimat" if is_id_single else "Analyze Sentence", type="primary", use_container_width=True):
        cleaned = user_text.strip()
        if len(cleaned.split()) < 2:
            st.warning(
                "Masukkan minimal 2 kata agar model dapat membaca konteks kalimat dengan baik."
                if is_id_single else
                "Please enter at least 2 words so the model can read the context properly."
            )
        else:
            with st.spinner("Memuat model & menganalisis kalimat..." if is_id_single else "Loading models & analyzing..."):
                sarkas_tok, sarkas_mod, sent_tok, sent_mod = load_models()

                if is_id_single:
                    text_for_model, err = translate_to_en(cleaned)
                    if err:
                        st.error(err)
                        st.stop()
                    safe_trans = html.escape(text_for_model)
                    st.markdown(
                        f'<div class="trans-box"><strong>Status Terjemahan (ID → EN):</strong> {safe_trans}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    text_for_model = cleaned
                    st.markdown(
                        '<div class="trans-box"><strong>Translation Status:</strong> Not required (direct English input).</div>',
                        unsafe_allow_html=True,
                    )

                res = analyze_text(
                    text_for_model, sarkas_tok, sarkas_mod, sent_tok, sent_mod,
                    lang="id" if is_id_single else "en"
                )

            card_cls = "result-sarcasm" if res["is_sarcastic"] else "result-normal"
            emoji = "😏" if res["is_sarcastic"] else "🙂"
            prefix = "Terdeteksi" if is_id_single else "Detected"
            conf_txt = "Tingkat Keyakinan Model" if is_id_single else "Model Confidence"

            st.markdown(
                f"""
                <div class="result-card {card_cls}">
                    <div class="result-label">{emoji} {prefix}: {res['sarkas_label']} ({res['sarkas_conf']:.2f}%)</div>
                    <div class="result-meta">{conf_txt}: {res['sarkas_conf']:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_a, col_b = st.columns(2)
            col_a.metric(
                "Probabilitas Sarkasme" if is_id_single else "Sarcasm Probability",
                f"{res['prob_sarkas']:.2f}%"
            )
            col_b.metric(
                "Probabilitas Non-Sarkasme" if is_id_single else "Non-Sarcasm Probability",
                f"{res['prob_non_sarkas']:.2f}%"
            )

            flip_title = "🔄 Hasil Sentiment-Flip" if is_id_single else "🔄 Sentiment-Flip Analysis"
            lbl_surf = "Sentimen Permukaan (Literal)" if is_id_single else "Surface Sentiment (Literal)"
            lbl_true = "Sentimen Sebenarnya" if is_id_single else "True Sentiment"
            conf_sub = f"{res['sent_conf']:.1f}% yakin" if is_id_single else f"{res['sent_conf']:.1f}% confidence"
            status_sub = res["true_sentiment"].split("(")[-1].rstrip(")") if "(" in res["true_sentiment"] else ""

            st.markdown(
                f"""
                <div class="flip-card">
                    <div style="font-weight:700; font-size:1.05rem; color:#f8fafc;">{flip_title}</div>
                    <div class="flip-flow">
                        <div class="flip-box">
                            <div class="flip-box-title">{lbl_surf}</div>
                            <div class="flip-box-val">{res['surface_sentiment']}</div>
                            <div class="flip-box-sub">{conf_sub}</div>
                        </div>
                        <div class="flip-arrow">➔</div>
                        <div class="flip-box">
                            <div class="flip-box-title">{lbl_true}</div>
                            <div class="flip-box-val">{res['true_short']}</div>
                            <div class="flip-box-sub">{status_sub}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            st.markdown(res["flip_note"])

            st.caption(
                "Catatan: Model paling akurat pada pola kontras kalimat. Sarkasme yang sangat bergantung pada "
                "konteks budaya lokal atau referensi tokoh spesifik masih menjadi ruang pengembangan selanjutnya."
                if is_id_single else
                "Note: The model performs best on lexical contrast patterns. Sarcasm heavily reliant on specific "
                "cultural context or public figure references remains an area for future improvement."
            )

# ================= TAB 2: ANALISIS MASSAL (BATCH) =================
with tab2:
    batch_lang = st.radio(
        "Bahasa input batch:",
        ["Bahasa Indonesia (Auto-Translate)", "Bahasa Inggris"],
        horizontal=True,
        key="batch_lang"
    )
    is_id_batch = batch_lang.startswith("Bahasa Indonesia")

    st.write(
        "Masukkan beberapa kalimat sekaligus (**1 baris = 1 kalimat**, maksimal 15 baris)."
        if is_id_batch else
        "Enter multiple sentences at once (**1 line = 1 sentence**, max 15 lines)."
    )

    if "batch_input_text" not in st.session_state:
        st.session_state.batch_input_text = ""
    if "selected_batch_ex" not in st.session_state:
        st.session_state.selected_batch_ex = None
    if st.session_state.get("last_batch_lang") != batch_lang:
        st.session_state.last_batch_lang = batch_lang
        st.session_state.selected_batch_ex = None

    def pilih_contoh_batch(ex_id, teks):
        st.session_state.selected_batch_ex = ex_id
        st.session_state.batch_input_text = teks

    st.write("**Coba contoh paket cepat:**" if is_id_batch else "**Try quick sample sets:**")
    if is_id_batch:
        b1_label = "Contoh Paket 1 (ID)"
        b1_text = (
            "Wah hebat banget pelayanannya, nunggu 2 jam baru dilayani.\n"
            "Makanannya enak dan pelayanannya ramah sekali.\n"
            "Senang sekali rasanya WiFi mati tepat saat mau kumpul tugas."
        )
        b2_label = "Contoh Paket 2 (ID)"
        b2_text = (
            "Keren banget sih, baru jam 8 pagi tapi tugas udah numpuk kayak gunung.\n"
            "Rapat evaluasi proyek akan dilaksanakan besok pagi di ruang kelas.\n"
            "Sungguh pengalaman luar biasa, laptop nge-hang pas lagi presentasi."
        )
    else:
        b1_label = "Sample Set 1 (EN)"
        b1_text = (
            "Oh wonderful, another 3-hour meeting that could have been an email.\n"
            "The food was delicious and the staff were very friendly.\n"
            "I just love it when the WiFi dies right before my deadline."
        )
        b2_label = "Sample Set 2 (EN)"
        b2_text = (
            "What a great morning, I spilled coffee all over my white shirt.\n"
            "The project evaluation meeting will be held tomorrow morning at nine.\n"
            "Nothing beats waiting two hours in traffic on a rainy Friday."
        )

    cb1, cb2 = st.columns(2)
    is_b1 = st.session_state.selected_batch_ex == "b1"
    is_b2 = st.session_state.selected_batch_ex == "b2"

    cb1.button(
        f"✓ {b1_label}" if is_b1 else b1_label,
        type="primary" if is_b1 else "secondary",
        use_container_width=True,
        on_click=pilih_contoh_batch,
        args=("b1", b1_text),
    )
    cb2.button(
        f"✓ {b2_label}" if is_b2 else b2_label,
        type="primary" if is_b2 else "secondary",
        use_container_width=True,
        on_click=pilih_contoh_batch,
        args=("b2", b2_text),
    )

    batch_input = st.text_area(
        "Daftar kalimat:" if is_id_batch else "Sentence list:",
        key="batch_input_text",
        height=140,
        placeholder=(
            "Ketik beberapa kalimat di sini (1 baris = 1 kalimat)..."
            if is_id_batch else
            "Type multiple sentences here (1 line = 1 sentence)..."
        )
    )

    if st.button("Analisis Semua Baris" if is_id_batch else "Analyze All Lines", type="primary", use_container_width=True):
        lines = [ln.strip() for ln in batch_input.splitlines() if len(ln.strip().split()) >= 2][:15]
        if not lines:
            st.warning(
                "Masukkan minimal satu kalimat (minimal 2 kata per baris)."
                if is_id_batch else
                "Please enter at least one sentence (minimum 2 words per line)."
            )
        else:
            with st.spinner(
                f"Menganalisis {len(lines)} kalimat..." if is_id_batch else f"Analyzing {len(lines)} sentences..."
            ):
                sarkas_tok, sarkas_mod, sent_tok, sent_mod = load_models()
                rows = []
                sarkas_count = 0
                non_sarkas_count = 0

                for ln in lines:
                    if is_id_batch:
                        en_text, err = translate_to_en(ln)
                        if err:
                            rows.append({
                                "Kalimat Asli": ln,
                                "Terjemahan (EN)": f"Error: {err}",
                                "Deteksi": "-",
                                "Confidence": "-",
                                "Sentimen Permukaan": "-",
                                "Sentimen Sebenarnya": "-",
                            })
                            continue

                        res = analyze_text(en_text, sarkas_tok, sarkas_mod, sent_tok, sent_mod, lang="id")
                        if res["is_sarcastic"]:
                            sarkas_count += 1
                        else:
                            non_sarkas_count += 1

                        rows.append({
                            "Kalimat Asli": ln,
                            "Terjemahan (EN)": en_text,
                            "Deteksi": res["sarkas_label"],
                            "Confidence": f"{res['sarkas_conf']:.2f}%",
                            "Sentimen Permukaan": res["surface_sentiment"],
                            "Sentimen Sebenarnya": res["true_sentiment"],
                        })
                    else:
                        res = analyze_text(ln, sarkas_tok, sarkas_mod, sent_tok, sent_mod, lang="en")
                        if res["is_sarcastic"]:
                            sarkas_count += 1
                        else:
                            non_sarkas_count += 1

                        rows.append({
                            "Original Text": ln,
                            "Prediction": res["sarkas_label"],
                            "Confidence": f"{res['sarkas_conf']:.2f}%",
                            "Surface Sentiment": res["surface_sentiment"],
                            "True Sentiment": res["true_sentiment"],
                        })

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Kalimat" if is_id_batch else "Total Sentences", len(lines))
            m2.metric("Sarkasme" if is_id_batch else "Sarcasm", sarkas_count)
            m3.metric("Non-Sarkasme" if is_id_batch else "Non-Sarcasm", non_sarkas_count)

            result_df = pd.DataFrame(rows)
            st.dataframe(result_df, use_container_width=True, hide_index=True)

            csv_data = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Hasil (CSV)" if is_id_batch else "⬇️ Download Results (CSV)",
                data=csv_data,
                file_name="hasil_ceksarkas_ai_id.csv" if is_id_batch else "ceksarkas_ai_results_en.csv",
                mime="text/csv",
                use_container_width=True
            )
