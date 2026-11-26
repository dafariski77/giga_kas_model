import os
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

# =====================================================================
# 1. DEFINISI FITUR INPUT (7 Fitur dari SQLite Lokal Flutter)
# =====================================================================
# Urutan array float32 yang dikirim Flutter ke ONNX WAJIB mengikuti urutan ini:
# [0] income_m1       : Pemasukan 1 bulan lalu (bulan berjalan/terakhir)
# [1] income_m2       : Pemasukan 2 bulan lalu
# [2] income_m3       : Pemasukan 3 bulan lalu
# [3] avg_expense_3m  : Rata-rata pengeluaran operasional 3 bulan terakhir
# [4] active_clients  : Jumlah klien/invoice unik yang membayar bulan ini
# [5] target_month    : Angka bulan depan yang diprediksi (1 = Jan ... 12 = Des)
# [6] income_cv       : Coefficient of Variation (StdDev / Mean 3 bulan terakhir)

FEATURE_NAMES = [
    "income_m1",
    "income_m2",
    "income_m3",
    "avg_expense_3m",
    "active_clients",
    "target_month",
    "income_cv"
]

# =====================================================================
# 2. GENERATOR DATA HISTORIS CASH FLOW FREELANCER (SIMULASI REALISTIS)
# =====================================================================
def generate_freelancer_cashflow_dataset(n_samples: int = 8000):
    """
    Mensimulasikan pola pendapatan freelancer Indonesia:
    - Tren bulanan, efek musiman (sepi awal tahun/Lebaran, ramai akhir kuartal/tahun),
    - Ketergantungan pada jumlah klien aktif & volatilitas (CV).
    """
    np.random.seed(42)
    X = np.zeros((n_samples, len(FEATURE_NAMES)), dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.float32)

    # Faktor musiman khas proyek/klien di Indonesia (Januari & pasca-Lebaran cenderung melambat, Q4 naik)
    seasonal_factors = {
        1: 0.82, 2: 0.90, 3: 1.05, 4: 0.88,
        5: 0.95, 6: 1.02, 7: 0.98, 8: 1.00,
        9: 1.05, 10: 1.08, 11: 1.15, 12: 1.22
    }

    for i in range(n_samples):
        # Basis pendapatan bulanan freelancer (Rp 3 juta s/d Rp 35 juta)
        base_income = np.random.uniform(3_000_000, 35_000_000)
        volatility = np.random.uniform(0.05, 0.55)  # Tingkat fluktuasi pendapatan

        # Simulasi pemasukan 3 bulan terakhir (dalam satuan jutaan agar stabil secara numerik)
        m3 = max(0.5, np.random.normal(base_income, base_income * volatility) / 1e6)
        m2 = max(0.5, np.random.normal(base_income, base_income * volatility) / 1e6)
        m1 = max(0.5, np.random.normal(base_income, base_income * volatility) / 1e6)

        mean_3m = (m1 + m2 + m3) / 3.0
        std_3m = np.std([m1, m2, m3])
        cv = std_3m / (mean_3m + 1e-5)

        # Pengeluaran rutin biasanya 35% - 75% dari rata-rata pemasukan
        avg_expense = mean_3m * np.random.uniform(0.35, 0.75)

        # Jumlah klien aktif bulan ini (1 - 8 klien)
        active_clients = float(np.random.randint(1, 9))
        target_month = float(np.random.randint(1, 13))

        # Formula target pemasukan bulan depan (dalam satuan juta Rupiah)
        # Bobot lebih besar pada bulan terakhir (m1) + tren + efek musiman + retensi klien
        trend = (m1 - m3) * 0.25
        client_boost = 1.0 + (active_clients - 3) * 0.03
        season_mult = seasonal_factors[int(target_month)]

        next_income = (0.50 * m1 + 0.30 * m2 + 0.20 * m3 + trend) * season_mult * client_boost
        next_income += np.random.normal(0, base_income * 0.08 / 1e6)  # Noise alami
        next_income = max(0.2, next_income)

        X[i] = [m1, m2, m3, avg_expense, active_clients, target_month, cv]
        y[i] = next_income

    return X, y

print("1/3 Membangun dataset deret waktu cash flow freelancer...")
X, y = generate_freelancer_cashflow_dataset(n_samples=10000)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================================================
# 3. TRAINING MODEL LIGHTGBM REGRESSOR (Ringan & Presisi Tinggi)
# =====================================================================
print("2/3 Melatih model LightGBM Regressor...")

# Batasi num_leaves & n_estimators agar ukuran file ONNX tetap sangat kecil (< 300 KB)
model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=120,
    learning_rate=0.06,
    num_leaves=23,
    max_depth=5,
    subsample_for_bin=5000,
    random_state=42,
    verbose=-1
)

model.fit(X_train, y_train)

# Evaluasi akurasi prediksi
y_pred = model.predict(X_test)
mape = mean_absolute_percentage_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print(f"   -> MAPE (Rata-rata persentase error): {mape:.2%}")
print(f"   -> RMSE (dalam jutaan Rupiah)      : Rp {rmse:.2f} Juta")

# =====================================================================
# 4. EKSPOR LIGHTGBM KE FORMAT ONNX MENGGUNAKAN ONNXMLTOOLS
# =====================================================================
print("3/3 Mengekspor model LightGBM ke format ONNX...")

initial_types = [("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))]
onnx_model = convert_lightgbm(
    model,
    initial_types=initial_types,
    target_opset=15
)

output_dir = "model"
onnx_filename = os.path.join(output_dir, "gigakas_income_predictor.onnx")
with open(onnx_filename, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"Selesai! Model ONNX tersimpan di: {onnx_filename}")
