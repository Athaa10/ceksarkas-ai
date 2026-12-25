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

# Warna khusus (biru) untuk card contoh yang sedang dipilih agar beda dari tombol Analisis (merah)
st.markdown(
    """
    <style>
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
    errors = []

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
    except Exception as e:
        errors.append(f"GTX: {e}")

    try:
        translated = MyMemoryTranslator(source="id-ID", target="en-GB").translate(text)
        if translated and translated.strip() and "MYMEMORY WARNING" not in translated.upper():
            return translated.strip(), None
    except Exception as e:
        errors.append(f"MyMemory: {e}")

    try:
        translated = GoogleTranslator(source="id", target="en").translate(text)
        if translated and translated.strip():
            return translated.strip(), None
    except Exception as e:
        errors.append(f"Google: {e}")

    return None, "Semua layanan terjemahan sedang sibuk. Coba lagi sebentar atau gunakan input Bahasa Inggris."

def analyze_text(text_en: str, sarkas_tok, sarkas_mod, sent_tok, sent_mod):
    s_inputs = sarkas_tok(
        text_en, return_tensors="pt", truncation=True, max_length=96, padding=True
    )
    with torch.no_grad():
        s_probs = torch.softmax(sarkas_mod(**s_inputs).logits, dim=-1)[0]

    prob_non_sarkas = float(s_probs[0]) * 100
    prob_sarkas = float(s_probs[1]) * 100
    is_sarcastic = prob_sarkas >= prob_non_sarkas
    sarkas_label = "Sarkasme" if is_sarcastic else "Non-Sarkasme"
    sarkas_conf = max(prob_sarkas, prob_non_sarkas)

    sent_inputs = sent_tok(
        text_en, return_tensors="pt", truncation=True, max_length=128, padding=True
    )
    with torch.no_grad():
        sent_probs = torch.softmax(sent_mod(**sent_inputs).logits, dim=-1)[0]

    id2label = sent_mod.config.id2label
    top_idx = int(torch.argmax(sent_probs))
    raw_sent = str(id2label[top_idx]).lower()
    sent_conf = float(sent_probs[top_idx]) * 100

    label_map = {"positive": "Positif", "neutral": "Netral", "negative": "Negatif"}
    surface_sentiment = label_map.get(raw_sent, "Netral")

    if is_sarcastic:
        if surface_sentiment == "Positif":
            true_sentiment = "Negatif (Terbalik oleh Sarkasme)"
            flip_note = "Kalimat terdengar memuji secara literal, tetapi karena terdeteksi sarkasme, maksud sebenarnya adalah **Negatif / Sindiran**."
        elif surface_sentiment == "Netral":
            true_sentiment = "Negatif (Sindiran Halus)"
            flip_note = "Kalimat terdengar datar/netral secara literal, tetapi mengandung **sindiran implisit**."
        else:
            true_sentiment = "Negatif (Kritik / Sarkasme Tajam)"
            flip_note = "Kalimat sudah bernada negatif dan diperkuat oleh gaya bahasa sarkasme."
    else:
        true_sentiment = f"{surface_sentiment} (Tetap / Jujur)"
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
    st.caption("Model Hub: `kentzieatata/ceksarkas-roberta`")

# --- HEADER ---
st.title("🔍 Cek Sarkas AI")
st.caption("Deteksi Sarkasme & **Sentiment-Flip** berbasis **RoBERTa-base (Fine-Tuned)**.")

tab1, tab2 = st.tabs(["🔎 Analisis Tunggal", "📋 Analisis Massal (Batch)"])

# ================= TAB 1: ANALISIS TUNGGAL =================
with tab1:
    bahasa = st.radio(
        "Pilih bahasa input:",
        ["Bahasa Indonesia (Auto-Translate ke Inggris)", "Bahasa Inggris (Langsung ke Model)"],
        horizontal=True
    )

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

    if bahasa.startswith("Bahasa Indonesia"):
        ex1_label = "Contoh Kalimat 1 (ID)"
        ex1_text = "Wah keren banget ya, macet 3 jam di jalan bikin hari ini makin indah."
        ex2_label = "Contoh Kalimat 2 (ID)"
        ex2_text = "Rapat evaluasi proyek akan dilaksanakan besok pagi pukul sembilan di ruang kelas."
    else:
        ex1_label = "Contoh Kalimat 1 (EN)"
        ex1_text = "Oh wonderful, another 3-hour meeting that could have been an email."
        ex2_label = "Contoh Kalimat 2 (EN)"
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
        "Masukkan kalimat yang ingin dianalisis:",
        key="input_text",
        height=110,
        placeholder="Ketik kalimat di sini..."
    )

    if st.button("Analisis Kalimat", type="primary", use_container_width=True):
        cleaned = user_text.strip()
        if len(cleaned.split()) < 2:
            st.warning("Masukkan minimal 2 kata agar model dapat membaca konteks kalimat dengan baik.")
        else:
            with st.spinner("Memuat model & menganalisis kalimat..."):
                sarkas_tok, sarkas_mod, sent_tok, sent_mod = load_models()

                if bahasa.startswith("Bahasa Indonesia"):
                    text_for_model, err = translate_to_en(cleaned)
                    if err:
                        st.error(err)
                        st.stop()
                    st.info(f"**Status Terjemahan (ID → EN):** {text_for_model}")
                else:
                    text_for_model = cleaned
                    st.info("**Status Terjemahan:** Tidak diperlukan (input langsung Bahasa Inggris).")

                res = analyze_text(text_for_model, sarkas_tok, sarkas_mod, sent_tok, sent_mod)

            st.divider()
            if res["is_sarcastic"]:
                st.error(f"### 😏 Terdeteksi: **{res['sarkas_label']}** ({res['sarkas_conf']:.2f}%)")
            else:
                st.success(f"### 🙂 Terdeteksi: **{res['sarkas_label']}** ({res['sarkas_conf']:.2f}%)")

            col_a, col_b = st.columns(2)
            col_a.metric("Probabilitas Sarkasme", f"{res['prob_sarkas']:.2f}%")
            col_b.metric("Probabilitas Non-Sarkasme", f"{res['prob_non_sarkas']:.2f}%")

            st.markdown("#### 🔄 Hasil Sentiment-Flip")
            col_s1, col_s2 = st.columns(2)
            col_s1.metric("Sentimen Permukaan (Literal)", res["surface_sentiment"], f"{res['sent_conf']:.1f}% yakin")
            col_s2.metric("Sentimen Sebenarnya", res["true_sentiment"].split(" (")[0])
            st.write(res["flip_note"])

            st.caption(
                "Catatan: Model paling akurat pada pola kontras kalimat. Sarkasme yang sangat bergantung pada "
                "konteks budaya lokal atau referensi tokoh spesifik masih menjadi ruang pengembangan selanjutnya."
            )

# ================= TAB 2: ANALISIS MASSAL (BATCH) =================
with tab2:
    st.write("Masukkan beberapa kalimat sekaligus (**1 baris = 1 kalimat**, maksimal 15 baris).")
    batch_lang = st.radio(
        "Bahasa input batch:",
        ["Bahasa Indonesia (Auto-Translate)", "Bahasa Inggris"],
        horizontal=True,
        key="batch_lang"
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

    st.write("**Coba contoh paket cepat:**")
    if batch_lang.startswith("Bahasa Indonesia"):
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
        b1_label = "Contoh Paket 1 (EN)"
        b1_text = (
            "Oh wonderful, another 3-hour meeting that could have been an email.\n"
            "The food was delicious and the staff were very friendly.\n"
            "I just love it when the WiFi dies right before my deadline."
        )
        b2_label = "Contoh Paket 2 (EN)"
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
        "Daftar kalimat:",
        key="batch_input_text",
        height=140,
        placeholder="Ketik beberapa kalimat di sini (1 baris = 1 kalimat)..."
    )

    if st.button("Analisis Semua Baris", type="primary", use_container_width=True):
        lines = [ln.strip() for ln in batch_input.splitlines() if len(ln.strip().split()) >= 2][:15]
        if not lines:
            st.warning("Masukkan minimal satu kalimat (minimal 2 kata per baris).")
        else:
            with st.spinner(f"Menganalisis {len(lines)} kalimat..."):
                sarkas_tok, sarkas_mod, sent_tok, sent_mod = load_models()
                rows = []
                for ln in lines:
                    if batch_lang.startswith("Bahasa Indonesia"):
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
                    else:
                        en_text = ln

                    res = analyze_text(en_text, sarkas_tok, sarkas_mod, sent_tok, sent_mod)
                    rows.append({
                        "Kalimat Asli": ln,
                        "Terjemahan (EN)": en_text,
                        "Deteksi": res["sarkas_label"],
                        "Confidence": f"{res['sarkas_conf']:.2f}%",
                        "Sentimen Permukaan": res["surface_sentiment"],
                        "Sentimen Sebenarnya": res["true_sentiment"],
                    })

            result_df = pd.DataFrame(rows)
            st.dataframe(result_df, use_container_width=True, hide_index=True)
            csv_data = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Hasil (CSV)",
                data=csv_data,
                file_name="hasil_ceksarkas_ai.csv",
                mime="text/csv",
                use_container_width=True
            )
