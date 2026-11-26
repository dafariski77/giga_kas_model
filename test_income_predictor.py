import os
import numpy as np
import onnxruntime as ort

output_dir = "model"
onnx_filename = os.path.join(output_dir, "gigakas_income_predictor.onnx")

# =====================================================================
# 5. SIMULASI INFERENSI & DETEKSI BULAN SEPI (CARA KERJA DI FLUTTER)
# =====================================================================
print("\n=== Simulasi Prediksi Bulan Depan & Deteksi Lean Month ===")
session = ort.InferenceSession(onnx_filename)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

def predict_lean_month_risk(m1_rp, m2_rp, m3_rp, expense_rp, clients, next_month):
    # Konversi ke satuan juta Rupiah sesuai skala saat training
    m1, m2, m3 = m1_rp / 1e6, m2_rp / 1e6, m3_rp / 1e6
    exp = expense_rp / 1e6
    
    mean_3m = (m1 + m2 + m3) / 3.0
    cv = float(np.std([m1, m2, m3]) / (mean_3m + 1e-5))
    
    input_vec = np.array([[m1, m2, m3, exp, float(clients), float(next_month), cv]], dtype=np.float32)
    pred_juta = float(session.run([output_name], {input_name: input_vec})[0][0][0])
    pred_rp = pred_juta * 1_000_000

    # Aturan Deteksi Bulan Sepi (Lean Month Alert)
    is_lean_month = pred_rp < (expense_rp * 1.15) or pred_rp < (mean_3m * 1e6 * 0.80)
    recommended_save_pct = 0.30 if (is_lean_month or cv > 0.30) else 0.15

    print(f"Histori 3 Bln  : Rp {m3_rp:,.0f} -> Rp {m2_rp:,.0f} -> Rp {m1_rp:,.0f}")
    print(f"Pengeluaran/bln: Rp {expense_rp:,.0f} | Klien Aktif: {clients} | Bulan Target: {next_month}")
    print(f"Prediksi Bln Dpn: Rp {pred_rp:,.0f}")
    print(f"Status Risiko  : {'⚠️ WASPADA BULAN SEPI' if is_lean_month else '✅ CASH FLOW AMAN'}")
    print(f"Saran Sisihkan : {recommended_save_pct:.0%} (Rp {m1_rp * recommended_save_pct:,.0f}) ke Kantong Darurat\n")

# Skenario 1: Freelancer dengan tren menurun menjelang Januari (bulan sepi)
predict_lean_month_risk(
    m1_rp=7_500_000, m2_rp=11_000_000, m3_rp=14_000_000,
    expense_rp=6_500_000, clients=2, next_month=1
)

# Skenario 2: Freelancer dengan pemasukan stabil & banyak klien menjelang Desember
predict_lean_month_risk(
    m1_rp=16_000_000, m2_rp=15_500_000, m3_rp=15_000_000,
    expense_rp=7_000_000, clients=5, next_month=12
)