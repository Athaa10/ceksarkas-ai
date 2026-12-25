# SENSE: Sarcasm-Aware Sentiment Engine 🙃

Web app buat mendeteksi kalimat **sarkasme** sekaligus melakukan **Sentiment-Flip**—biar ketahuan mana pujian tulus dan mana sindiran halus, ditenagai model **RoBERTa-base (Fine-Tuned)**.

- **Coba Langsung (24/7):** [ceksarkas.streamlit.app](https://ceksarkas.streamlit.app) 👀
- **Model di Hugging Face:** [kentzieatata/ceksarkas-roberta](https://huggingface.co/kentzieatata/ceksarkas-roberta) 🧠

---

## Kenapa Bikin Ini? 🫠
Model analisis sentimen biasa sering "ketipu" sama kalimat sarkas. Contohnya: *"Wah keren banget ya, macet 3 jam di jalan bikin hari ini makin indah"*—kalimat ini sering kebaca **Positif** cuma gara-gara ada kata *"keren"* dan *"indah"*.

**SENSE** ngecek dulu apakah kalimatnya sarkas atau nggak. Kalau iya, sentimennya otomatis dibalik (**Sentiment-Flip**) supaya hasilnya sesuai sama maksud asli si penulis.

## Cara Kerjanya Gimana? 💭
1. **Input Teks (ID / EN)** — Bisa cek satu kalimat (*Single*) atau borongan sampai 15 baris sekaligus (*Batch*).
2. **Auto-Translate (ID → EN)** — Input Bahasa Indonesia diterjemahkan otomatis pakai 3 jalur cadangan (`Google Translate API`, `MyMemory`, `deep-translator`) biar hasilnya bersih dan nggak gampang kena *rate-limit*.
3. **Deteksi Sarkasme** — Klasifikasi `Sarkasme` vs `Non-Sarkasme` menggunakan `kentzieatata/ceksarkas-roberta`.
4. **Cek Sentimen Permukaan** — Membaca nada literal kalimat pakai `cardiffnlp/twitter-roberta-base-sentiment-latest`.
5. **Sentiment-Flip** — Kalau terdeteksi sarkas, sentimen permukaannya langsung dibalik ke maksud aslinya.

## Dataset & Hasil Eksperimen 🧪
Model dilatih dari gabungan **14.370 data seimbang** lintas dua domain: media sosial (`cardiffnlp/tweet_eval` subset `irony`) dan berita satir (`News Headlines Sarcasm Dataset v2`), dengan pembagian *stratified* **80% Train (11.496) · 10% Val (1.437) · 10% Test (1.437)**.

| Model | Overall Accuracy | Macro F1 | News Headline | Tweet Social |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (TF-IDF + Linear SVM) | 73.28% | 73.28% | 77.20% | 64.30% |
| DistilBERT (Fine-Tuned) | 81.98% | 81.97% | 87.50% | 69.34% |
| **RoBERTa-base (Fine-Tuned — Final)** | **84.69%** | **84.67%** | **90.00%** | **72.54%** |

## Fitur yang Bisa Dicoba 💬
- **Analisis Tunggal:** Ada tombol contoh cepat, status terjemahan (ID → EN), probabilitas sarkasme, plus visualisasi alur *Sentiment-Flip*.
- **Analisis Massal (Batch):** Uji banyak kalimat sekaligus, lihat ringkasan statistiknya, lalu *download* hasilnya ke **CSV** (otomatis ikut Bahasa Indonesia atau Inggris sesuai pilihan).

## Catatan & Ruang Pengembangan 📝
- Karena model dilatih pada teks Bahasa Inggris, akurasi input Bahasa Indonesia masih ikut bergantung pada hasil terjemahan otomatis.
- Sarkasme yang sangat mengandalkan konteks budaya lokal atau nama tokoh tertentu butuh *world knowledge* tambahan—ini jadi PR menarik buat pengembangan selanjutnya (misalnya *fine-tuning* dataset lokal Indonesia atau integrasi LLM).
