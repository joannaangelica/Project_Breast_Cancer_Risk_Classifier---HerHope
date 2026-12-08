import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
#  BANNER
# ─────────────────────────────────────────
print("=" * 60)
print("          H E R   H O P E")
print("   Breast Cancer Risk Classifier")
print("=" * 60)

# ─────────────────────────────────────────
#  1. LOAD DATASET
# ─────────────────────────────────────────
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print("\n===== DATA HEAD (5 Baris Pertama) =====")
print(df.head().to_string())

print("\n===== DATA TAIL (5 Baris Terakhir) =====")
print(df.tail().to_string())

print("\n===== SHAPE DATA =====")
print(f"Jumlah Baris : {df.shape[0]}")
print(f"Jumlah Kolom : {df.shape[1]}")

print("\n===== INFO DATA =====")
df.info()

print("\n===== DESKRIPSI STATISTIK DATA =====")
print(df.describe().to_string())

print("\n===== DISTRIBUSI KELAS =====")
print(f"Malignant (0) : {(df['target'] == 0).sum()} data")
print(f"Benign    (1) : {(df['target'] == 1).sum()} data")

# ─────────────────────────────────────────
#  2. SELEKSI 15 FITUR PALING BERPENGARUH
# ─────────────────────────────────────────
print("\n===== SELEKSI 15 FITUR TERPENTING =====")
correlation = df.corr()['target'].drop('target').abs().sort_values(ascending=False)
top_15_features = correlation.head(15).index.tolist()

print("15 Fitur dengan korelasi tertinggi terhadap target:")
for i, feat in enumerate(top_15_features, 1):
    print(f"  {i:2}. {feat:45s}  (corr = {correlation[feat]:.4f})")

# ─────────────────────────────────────────
#  3. PERSIAPAN DATA
# ─────────────────────────────────────────
X = df[top_15_features]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\n===== PEMBAGIAN DATA =====")
print(f"Data Training : {X_train.shape[0]} sampel")
print(f"Data Testing  : {X_test.shape[0]} sampel")
print(f"Jumlah Fitur  : {X_train.shape[1]} fitur")

# ─────────────────────────────────────────
#  4. MEMBANGUN MODEL ANN
# ─────────────────────────────────────────
model = Sequential([
    Dense(128, activation='relu', input_shape=(15,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ─────────────────────────────────────────
#  5. TRAINING MODEL
# ─────────────────────────────────────────
print("\n===== PROSES TRAINING MODEL =====")
print(f"{'Epoch':>6}  {'Loss':>10}  {'Accuracy':>10}  {'Val Loss':>10}  {'Val Acc':>10}")
print("-" * 57)

class EpochPrinter(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(
            f"  {epoch+1:>4}  "
            f"{logs.get('loss', 0):>10.4f}  "
            f"{logs.get('accuracy', 0)*100:>9.2f}%  "
            f"{logs.get('val_loss', 0):>10.4f}  "
            f"{logs.get('val_accuracy', 0)*100:>9.2f}%"
        )

history = model.fit(
    X_train_scaled, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=0,
    callbacks=[EpochPrinter()]
)

# ─────────────────────────────────────────
#  6. EVALUASI MODEL
# ─────────────────────────────────────────
print("\n===== EVALUASI MODEL =====")
loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy*100:.2f}%")

y_pred_proba = model.predict(X_test_scaled, verbose=0)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred,
      target_names=['Malignant (Ganas)', 'Benign (Jinak)']))

print("===== CONFUSION MATRIX =====")
cm = confusion_matrix(y_test, y_pred)
print(f"                  Predicted")
print(f"                  Malignant  Benign")
print(f"Actual  Malignant   {cm[0][0]:>5}     {cm[0][1]:>5}")
print(f"        Benign      {cm[1][0]:>5}     {cm[1][1]:>5}")

# ─────────────────────────────────────────
#  7. CONTOH PREDIKSI 3 DATA TEST
# ─────────────────────────────────────────
print("\n===== CONTOH PREDIKSI 3 DATA TEST =====")
sample_proba = model.predict(X_test_scaled[:3], verbose=0)
sample_pred  = (sample_proba > 0.5).astype(int).flatten()

for i, (pred, prob) in enumerate(zip(sample_pred, sample_proba.flatten())):
    label = "Benign (Jinak)" if pred == 1 else "Malignant (Ganas)"
    print(f"  Data ke-{i+1}: {label}  (probabilitas = {prob:.4f})")

# ─────────────────────────────────────────
#  8. PREDIKSI DATA BARU + SARAN KESEHATAN
# ─────────────────────────────────────────
def saran_kesehatan(prediksi, probabilitas):
    print("\n" + "=" * 60)
    print("       HASIL PREDIKSI & SARAN KESEHATAN")
    print("=" * 60)

    if prediksi == 0:
        print("\n  ⚠  Hasil Prediksi : MALIGNANT (Kanker Ganas)")
        print(f"     Probabilitas   : {probabilitas:.2%}")
        print("\n  ── SARAN UNTUK ANDA ──────────────────────────────────")
        saran = [
            ("🏥", "Segera periksakan diri ke dokter spesialis onkologi"),
            ("   ", "atau bedah untuk konfirmasi dan penanganan lebih lanjut."),
            ("🩺", "Lakukan pemeriksaan lanjutan seperti biopsi, MRI,"),
            ("   ", "atau mammografi sesegera mungkin."),
            ("💊", "Ikuti anjuran terapi dokter — kemoterapi, radioterapi,"),
            ("   ", "atau operasi sesuai stadium yang ditemukan."),
            ("🥗", "Jaga pola makan: perbanyak sayur & buah,"),
            ("   ", "kurangi makanan olahan, lemak jenuh, dan gula berlebih."),
            ("🏃", "Lakukan olahraga ringan-sedang minimal 30 menit per hari."),
            ("🧘", "Kelola stres — meditasi, dukungan keluarga, komunitas pasien."),
            ("🚭", "Hindari rokok, alkohol, dan paparan bahan kimia berbahaya."),
            ("📅", "Jadwalkan kontrol rutin setiap 1-3 bulan."),
            ("💙", "Tetap semangat — deteksi dini meningkatkan peluang kesembuhan."),
        ]
    else:
        print("\n  ✅  Hasil Prediksi : BENIGN (Tidak Ganas / Jinak)")
        print(f"     Probabilitas   : {probabilitas:.2%}")
        print("\n  ── SARAN UNTUK ANDA ──────────────────────────────────")
        saran = [
            ("🎉", "Kabar baik! Hasil prediksi menunjukkan tumor jinak."),
            ("   ", "Tetap lakukan pemeriksaan medis untuk memastikan."),
            ("🏃", "Pertahankan gaya hidup aktif: olahraga rutin minimal"),
            ("   ", "150 menit per minggu."),
            ("🥦", "Pola makan sehat: bergizi seimbang, kaya serat,"),
            ("   ", "rendah lemak jenuh, dan minim gula tambahan."),
            ("💧", "Minum air putih cukup (8 gelas/hari), tidur 7-8 jam."),
            ("🚭", "Hindari rokok dan alkohol untuk menjaga kesehatan sel."),
            ("🧘", "Kelola stres melalui relaksasi, hobi, aktivitas sosial."),
            ("📅", "Lakukan SADARI setiap bulan dan mammografi rutin."),
            ("🩺", "Tetap kontrol ke dokter secara berkala."),
            ("💚", "Jaga kesehatan — pencegahan lebih baik dari pengobatan!"),
        ]

    for icon, text in saran:
        print(f"  {icon}  {text}")

    print("\n" + "=" * 60)
    print("  ⚠  PERHATIAN: Hasil ini adalah prediksi model AI dan")
    print("     BUKAN pengganti diagnosis medis profesional.")
    print("     Selalu konsultasikan dengan dokter Anda.")
    print("=" * 60)


# ── Prediksi baris pertama dataset ──
print("\n===== PREDIKSI DATA SAMPEL (Baris Pertama Dataset) =====")
sample_data        = X.iloc[0].values.reshape(1, -1)
sample_data_scaled = scaler.transform(sample_data)

prediction_proba  = model.predict(sample_data_scaled, verbose=0)[0][0]
prediction_label  = 1 if prediction_proba > 0.5 else 0

print(f"  Nilai aktual : {'Benign (Jinak)' if y.iloc[0] == 1 else 'Malignant (Ganas)'}")
saran_kesehatan(prediction_label, prediction_proba)