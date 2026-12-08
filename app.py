import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Her Hope",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;1,400&family=DM+Sans:wght@300;400;500&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #fff8f6 0%, #ffe5d9 50%, #ffd6d6 100%);
    color: #5c4a52;
}
.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 3rem; font-weight: 700;
    background: linear-gradient(90deg, #ff8fab 0%, #e05c8a 50%, #ff8fab 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0; letter-spacing: 0.04em;
}
.hero-sub {
    color: #b07090; font-size: 0.9rem;
    letter-spacing: 0.18em; text-transform: uppercase; margin-top: 0.4rem;
}
.hero-divider {
    width: 60px; height: 2px;
    background: linear-gradient(90deg, transparent, #e05c8a, transparent);
    margin: 1.2rem auto 0;
}
.metric-card {
    background: rgba(224,92,138,0.08);
    border: 1px solid rgba(224,92,138,0.22);
    border-radius: 14px; padding: 1rem 0.8rem; text-align: center;
}
.metric-val {
    font-family: 'Playfair Display', serif;
    font-size: 1.7rem; color: #ff8fab; font-weight: 700; line-height: 1.1;
}
.metric-lbl {
    font-size: 0.72rem; color: #a06080;
    text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.25rem;
}
.sec-header {
    font-family: 'Playfair Display', serif; font-size: 1.25rem; color: #ff8fab;
    margin: 1.8rem 0 0.8rem; padding-bottom: 0.4rem;
    border-bottom: 1px solid rgba(224,92,138,0.2);
}
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #c0395f, #e05c8a) !important;
    color: white !important; border: none !important;
    border-radius: 12px !important; padding: 0.7rem 0 !important;
    font-size: 1rem !important; font-weight: 600 !important;
    letter-spacing: 0.06em !important; width: 100%; transition: opacity 0.2s;
}
div[data-testid="stButton"] > button:hover { opacity: 0.88 !important; }
.res-box { border-radius: 16px; padding: 1.6rem 2rem; margin: 1rem 0 0.5rem; }
.res-malignant {
    background: linear-gradient(135deg,rgba(220,50,60,0.13),rgba(160,20,30,0.08));
    border: 1.5px solid rgba(255,90,90,0.45);
}
.res-benign {
    background: linear-gradient(135deg,rgba(40,200,110,0.12),rgba(20,150,80,0.07));
    border: 1.5px solid rgba(50,220,130,0.4);
}
.res-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.55rem; font-weight: 700; margin-bottom: 0.3rem;
}
.res-prob { font-size: 0.88rem; color: #b07090; margin-top: 0.2rem; }
.prob-wrap { margin: 1rem 0 0.3rem; }
.prob-track {
    height: 10px; background: rgba(255,255,255,0.07);
    border-radius: 99px; overflow: hidden; margin-top: 0.4rem;
}
.prob-fill-m { height:100%; background:linear-gradient(90deg,#ff4e4e,#ff8b8b); border-radius:99px; }
.prob-fill-b { height:100%; background:linear-gradient(90deg,#2ecc71,#7defa7); border-radius:99px; }
.saran-wrap { margin-top: 1rem; }
.saran-item {
    display: flex; align-items: flex-start; gap: 0.75rem;
    padding: 0.65rem 0; border-bottom: 1px solid rgba(224,92,138,0.1);
    font-size: 0.91rem; line-height: 1.55; color: #a8407d;                               #ini untuk warna teks di saran kesehatan
}
.saran-item:last-child { border-bottom: none; }
.saran-icon { font-size: 1.15rem; flex-shrink: 0; padding-top: 0.05rem; }
.disclaimer {
    background: rgba(255,200,80,0.06); border: 1px solid rgba(255,200,80,0.22);
    border-radius: 10px; padding: 0.8rem 1.1rem;
    font-size: 0.8rem; color: #d4a84b; margin-top: 1.2rem; line-height: 1.6;
}
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════
#  FUNGSI TRAINING 
#  Di sini di-cache agar tidak training ulang
# ══════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def prepare():
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout

    # Load & prep data 
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    corr  = df.corr()['target'].drop('target').abs().sort_values(ascending=False)
    top15 = corr.head(15).index.tolist()

    X = df[top15]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    epoch_logs = []
    class EpochLog(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            epoch_logs.append({
                'Epoch':          epoch + 1,
                'Loss':           round(logs.get('loss', 0), 4),
                'Accuracy (%)':   round(logs.get('accuracy', 0) * 100, 2),
                'Val Loss':       round(logs.get('val_loss', 0), 4),
                'Val Accuracy (%)': round(logs.get('val_accuracy', 0) * 100, 2),
            })

    # Arsitektur ANN sederhana
    model = Sequential([
        Dense(128, activation='relu', input_shape=(15,)),
        Dropout(0.3),
        Dense(64,  activation='relu'),
        Dropout(0.2),
        Dense(32,  activation='relu'),
        Dense(1,   activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(Xtr, y_train, epochs=20, batch_size=32,
              validation_split=0.2, verbose=0, callbacks=[EpochLog()])

    loss, acc = model.evaluate(Xte, y_test, verbose=0)
    yp  = (model.predict(Xte, verbose=0) > 0.5).astype(int).flatten()
    cm  = confusion_matrix(y_test, yp)
    cr  = classification_report(y_test, yp,
          target_names=['Malignant', 'Benign'], output_dict=True)

    return dict(
        df=df, top15=top15, corr=corr,
        X=X, y=y, scaler=scaler, model=model,
        n_train=X_train.shape[0], n_test=X_test.shape[0],
        loss=loss, acc=acc,
        cm=cm, cr=cr, epoch_logs=epoch_logs
    )


with st.spinner("⏳ Melatih model, harap tunggu..."):
    R = prepare()

# ── Saran konten ─────────────────────────────────────────
SARAN_MALIGNANT = [
    ("🏥", "Segera periksakan diri ke dokter spesialis onkologi atau bedah untuk konfirmasi dan penanganan lebih lanjut."),
    ("🩺", "Lakukan pemeriksaan lanjutan seperti biopsi, MRI, atau mammografi sesegera mungkin."),
    ("💊", "Ikuti anjuran terapi dokter — kemoterapi, radioterapi, atau operasi sesuai stadium yang ditemukan."),
    ("🥗", "Jaga pola makan: perbanyak sayur & buah, kurangi makanan olahan, lemak jenuh, dan gula berlebih."),
    ("🏃", "Lakukan olahraga ringan-sedang (jalan kaki, yoga, renang) minimal 30 menit per hari."),
    ("🧘", "Kelola stres dengan baik — meditasi, dukungan keluarga, atau komunitas pasien kanker."),
    ("🚭", "Hindari rokok, alkohol, dan paparan bahan kimia berbahaya."),
    ("📅", "Jadwalkan kontrol rutin setiap 1–3 bulan untuk memantau perkembangan kondisi."),
    ("💙", "Tetap semangat — deteksi dini dan penanganan tepat sangat meningkatkan peluang kesembuhan."),
]
SARAN_BENIGN = [
    ("🎉", "Kabar baik! Hasil prediksi menunjukkan tumor jinak. Tetap lakukan pemeriksaan medis untuk memastikan."),
    ("🏃", "Pertahankan gaya hidup aktif: olahraga rutin minimal 150 menit per minggu."),
    ("🥦", "Pola makan sehat: konsumsi makanan bergizi seimbang, kaya serat, rendah lemak jenuh."),
    ("💧", "Minum air putih cukup (8 gelas/hari) dan istirahat tidur 7–8 jam setiap malam."),
    ("🚭", "Hindari rokok dan alkohol untuk menjaga kesehatan sel."),
    ("🧘", "Kelola stres melalui relaksasi, hobi, atau aktivitas sosial yang menyenangkan."),
    ("📅", "Lakukan SADARI (Periksa Payudara Sendiri) setiap bulan dan mammografi rutin."),
    ("🩺", "Tetap kontrol ke dokter secara berkala meski kondisi saat ini baik."),
    ("💚", "Jaga kesehatan Anda — pencegahan lebih baik dari pengobatan!"),
]

# ══════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:2.5rem 1rem 1rem">
  <div class="hero-title">🎀 Her Hope</div>
  <div class="hero-sub">Breast Cancer Risk Classifier</div>
  <div class="hero-divider"></div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
for col, val, lbl in [
    (c1, R['df'].shape[0],              "Total Data"),
    (c2, "15",                           "Fitur Terpilih"),
    (c3, f"{R['acc']*100:.1f}%",         "Akurasi Model"),
    (c4, f"{R['n_train']} / {R['n_test']}", "Train / Test"),
]:
    col.markdown(f"""<div class="metric-card">
        <div class="metric-val">{val}</div>
        <div class="metric-lbl">{lbl}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
tab_pred, tab_data, tab_model = st.tabs(["🔬 Prediksi", "📊 Eksplorasi Data", "🧠 Training Model"])


# ══════════════════════════════════════════
#  TAB 1 — PREDIKSI
# ══════════════════════════════════════════
with tab_pred:
    st.markdown('<div class="sec-header">Masukkan Nilai Fitur</div>', unsafe_allow_html=True)
    st.markdown("Isi nilai 15 fitur di bawah ini, atau centang untuk memakai data sampel dari dataset.")

    use_sample = st.checkbox("Gunakan data sampel (baris pertama dataset)", value=True)

    input_vals = {}
    cols3 = st.columns(3)
    for i, feat in enumerate(R['top15']):
        default = float(R['X'].iloc[0][feat]) if use_sample else float(R['X'][feat].mean())
        input_vals[feat] = cols3[i % 3].number_input(feat, value=round(default, 5), format="%.5f", key=feat)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍  Prediksi Sekarang", use_container_width=True):
        arr        = np.array([[input_vals[f] for f in R['top15']]])
        arr_scaled = R['scaler'].transform(arr)
        proba      = float(R['model'].predict(arr_scaled, verbose=0)[0][0])
        label      = 1 if proba > 0.5 else 0
        prob_b     = proba
        prob_m     = 1 - proba

        if label == 0:
            st.markdown(f"""<div class="res-box res-malignant">
                <div class="res-title" style="color:#ff6b6b">⚠️ MALIGNANT — Kanker Ganas</div>
                <div class="res-prob">Model memprediksi tumor bersifat <b>ganas</b></div>
            </div>""", unsafe_allow_html=True)
            st.markdown(f"""<div class="prob-wrap">
                <div style="font-size:0.83rem;color:#b07090;letter-spacing:0.07em">PROBABILITAS</div>
                <div style="display:flex;gap:2rem;margin-top:0.6rem">
                    <div style="flex:1">
                        <div style="font-size:0.78rem;color:#ff8b8b">Malignant &nbsp;<b style="color:#ff5555;font-size:1rem">{prob_m:.1%}</b></div>
                        <div class="prob-track"><div class="prob-fill-m" style="width:{prob_m*100:.1f}%"></div></div>
                    </div>
                    <div style="flex:1">
                        <div style="font-size:0.78rem;color:#7defa7">Benign &nbsp;<b style="color:#2ecc71;font-size:1rem">{prob_b:.1%}</b></div>
                        <div class="prob-track"><div class="prob-fill-b" style="width:{prob_b*100:.1f}%"></div></div>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)
            st.markdown('<div class="sec-header">💬 Saran Kesehatan</div>', unsafe_allow_html=True)
            items = "".join([f'<div class="saran-item"><span class="saran-icon">{ic}</span><span>{tx}</span></div>' for ic, tx in SARAN_MALIGNANT])
            st.markdown(f'<div class="saran-wrap">{items}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="res-box res-benign">
                <div class="res-title" style="color:#3cdc8c">✅ BENIGN — Tumor Jinak</div>
                <div class="res-prob">Model memprediksi tumor bersifat <b>jinak</b></div>
            </div>""", unsafe_allow_html=True)
            st.markdown(f"""<div class="prob-wrap">
                <div style="font-size:0.83rem;color:#b07090;letter-spacing:0.07em">PROBABILITAS</div>
                <div style="display:flex;gap:2rem;margin-top:0.6rem">
                    <div style="flex:1">
                        <div style="font-size:0.78rem;color:#7defa7">Benign &nbsp;<b style="color:#2ecc71;font-size:1rem">{prob_b:.1%}</b></div>
                        <div class="prob-track"><div class="prob-fill-b" style="width:{prob_b*100:.1f}%"></div></div>
                    </div>
                    <div style="flex:1">
                        <div style="font-size:0.78rem;color:#ff8b8b">Malignant &nbsp;<b style="color:#ff5555;font-size:1rem">{prob_m:.1%}</b></div>
                        <div class="prob-track"><div class="prob-fill-m" style="width:{prob_m*100:.1f}%"></div></div>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)
            st.markdown('<div class="sec-header">💬 Saran Kesehatan</div>', unsafe_allow_html=True)
            items = "".join([f'<div class="saran-item"><span class="saran-icon">{ic}</span><span>{tx}</span></div>' for ic, tx in SARAN_BENIGN])
            st.markdown(f'<div class="saran-wrap">{items}</div>', unsafe_allow_html=True)

        st.markdown("""<div class="disclaimer">
            ⚠️ <b>Perhatian:</b> Hasil ini merupakan prediksi model AI dan
            <b>BUKAN pengganti diagnosis medis profesional</b>.
            Selalu konsultasikan dengan dokter atau tenaga medis Anda.
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════
#  TAB 2 — EKSPLORASI DATA
# ══════════════════════════════════════════
with tab_data:
    st.markdown('<div class="sec-header">Head &amp; Tail Dataset</div>', unsafe_allow_html=True)
    st.markdown("**5 Baris Pertama (Head)**")
    st.dataframe(R['df'].head(), use_container_width=True)
    st.markdown("**5 Baris Terakhir (Tail)**")
    st.dataframe(R['df'].tail(), use_container_width=True)

    st.markdown('<div class="sec-header">Deskripsi Statistik</div>', unsafe_allow_html=True)
    st.dataframe(R['df'].describe(), use_container_width=True)

    st.markdown('<div class="sec-header">15 Fitur Terpenting</div>', unsafe_allow_html=True)
    feat_df = pd.DataFrame({
        'No':              range(1, 16),
        'Nama Fitur':      R['top15'],
        'Korelasi Absolut': [round(R['corr'][f], 4) for f in R['top15']]
    })
    st.dataframe(feat_df, use_container_width=True, hide_index=True)
    st.bar_chart(pd.Series([R['corr'][f] for f in R['top15']], index=R['top15']))

    st.markdown('<div class="sec-header">Distribusi Kelas</div>', unsafe_allow_html=True)
    dist = pd.DataFrame({
        'Kelas':  ['Malignant (Ganas)', 'Benign (Jinak)'],
        'Jumlah': [(R['df']['target'] == 0).sum(), (R['df']['target'] == 1).sum()]
    })
    ca, cb = st.columns(2)
    ca.dataframe(dist, hide_index=True, use_container_width=True)
    cb.bar_chart(dist.set_index('Kelas'))


# ══════════════════════════════════════════
#  TAB 3 — TRAINING MODEL
# ══════════════════════════════════════════
with tab_model:
    st.markdown('<div class="sec-header">Log Training per Epoch</div>', unsafe_allow_html=True)
    epoch_df = pd.DataFrame(R['epoch_logs'])
    st.dataframe(epoch_df, use_container_width=True, hide_index=True)

    cl, ca2 = st.columns(2)
    with cl:
        st.markdown("**Loss per Epoch**")
        st.line_chart(pd.DataFrame({
            'Train Loss': [e['Loss']     for e in R['epoch_logs']],
            'Val Loss':   [e['Val Loss'] for e in R['epoch_logs']],
        }, index=range(1, 21)))
    with ca2:
        st.markdown("**Accuracy per Epoch**")
        st.line_chart(pd.DataFrame({
            'Train Acc': [e['Accuracy (%)']     for e in R['epoch_logs']],
            'Val Acc':   [e['Val Accuracy (%)'] for e in R['epoch_logs']],
        }, index=range(1, 21)))

    st.markdown('<div class="sec-header">Evaluasi Model</div>', unsafe_allow_html=True)
    mc1, mc2 = st.columns(2)
    mc1.metric("Test Loss",     f"{R['loss']:.4f}")
    mc2.metric("Test Accuracy", f"{R['acc']*100:.2f}%")

    st.markdown('<div class="sec-header">Classification Report</div>', unsafe_allow_html=True)
    cr = R['cr']
    cr_df = pd.DataFrame({
        'Kelas':     ['Malignant', 'Benign', 'Macro Avg', 'Weighted Avg'],
        'Precision': [round(cr['Malignant']['precision'],3), round(cr['Benign']['precision'],3),
                      round(cr['macro avg']['precision'],3), round(cr['weighted avg']['precision'],3)],
        'Recall':    [round(cr['Malignant']['recall'],3),    round(cr['Benign']['recall'],3),
                      round(cr['macro avg']['recall'],3),    round(cr['weighted avg']['recall'],3)],
        'F1-Score':  [round(cr['Malignant']['f1-score'],3),  round(cr['Benign']['f1-score'],3),
                      round(cr['macro avg']['f1-score'],3),  round(cr['weighted avg']['f1-score'],3)],
    })
    st.dataframe(cr_df, hide_index=True, use_container_width=True)

    st.markdown('<div class="sec-header">Confusion Matrix</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(
        R['cm'],
        index=['Actual Malignant', 'Actual Benign'],
        columns=['Predicted Malignant', 'Predicted Benign']
    ), use_container_width=True)