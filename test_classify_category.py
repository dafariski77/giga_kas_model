import os
import numpy as np
import onnxruntime as ort

CATEGORIES = [
    "Internet & Software",        # 0
    "Client Meeting & F&B",       # 1
    "Transportasi & Perjalanan",  # 2
    "Peralatan Kerja & ATK",      # 3
    "Lain-lain"                   # 4
]

output_dir = "model"
onnx_filename = os.path.join(output_dir, "gigakas_receipt_pipeline.onnx")

# =====================================================================
# 6. UJI INFERENSI ONNX RUNTIME (Simulasi Pemanggilan di Flutter)
# =====================================================================
print("\n=== Simulasi Pemanggilan dari Flutter (Input String Mentah) ===")
session = ort.InferenceSession(onnx_filename)
input_name = session.get_inputs()[0].name
label_output_name = session.get_outputs()[0].name
prob_output_name = session.get_outputs()[1].name

def test_raw_string_inference(ocr_text: str):
    # Flutter cukup mengirim string mentah berbentuk [[text]]
    input_data = np.array([[ocr_text]], dtype=object)
    pred_id, probs = session.run([label_output_name, prob_output_name], {input_name: input_data})
    
    idx = int(pred_id[0])
    confidence = float(probs[0][idx])
    print(f"Teks OCR : '{ocr_text}'")
    print(f"Kategori : {CATEGORIES[idx]} ({confidence:.2%})\n")

test_raw_string_inference("STRUK KOPI KENANGAN RUKO SUDIRMAN ES KOPI SUSU 24.000")
test_raw_string_inference("PEMBAYARAN TAGIHAN INDIHOME FIBER 350.000")
test_raw_string_inference("SPBU PERTAMINA 34.12902 PERTAMAX 50.000")
test_raw_string_inference("GRAMEDIA BUKU CATATAN DAN PULPEN 45.500")