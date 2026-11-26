import os
import re
import numpy as np
from datasets import load_dataset
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType

# =====================================================================
# 1. DEFINISI KATEGORI TARGET (GigaKas Freelancer App)
# =====================================================================
CATEGORIES = [
    "Internet & Software",        # 0
    "Client Meeting & F&B",       # 1
    "Transportasi & Perjalanan",  # 2
    "Peralatan Kerja & ATK",      # 3
    "Lain-lain"                   # 4
]

def clean_text(text: str) -> str:
    """Membersihkan karakter aneh namun mempertahankan huruf & angka."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# =====================================================================
# 2. MEMUAT DATASET PUBLIK DARI HUGGING FACE & MAPPING KATEGORI
# =====================================================================
print("Mengunduh dataset transaksi dari Hugging Face...")
# Menggunakan subset dari mitulshah/transaction-categorization (streaming=True agar hemat RAM & cepat)
hf_stream = load_dataset("mitulshah/transaction-categorization", split="train", streaming=True)

# Pemetaan label dataset publik ke 5 kategori GigaKas
CATEGORY_MAPPING = {
    "Utilities": 0,
    "Software": 0,
    "Telecom": 0,
    "Food & Dining": 1,
    "Restaurants": 1,
    "Coffee Shops": 1,
    "Transportation": 2,
    "Travel": 2,
    "Gas & Fuel": 2,
    "Office Supplies": 3,
    "Electronics": 3,
    "Shopping": 4,
    "Healthcare": 4,
    "Entertainment": 4
}

hf_texts, hf_labels = [], []
target_per_class = 600  # Ambil 600 sampel per kategori agar seimbang
class_counts = {i: 0 for i in range(len(CATEGORIES))}

for row in hf_stream:
    raw_cat = row.get("category", "")
    desc = row.get("transaction_description", "")
    
    if raw_cat in CATEGORY_MAPPING and desc:
        mapped_id = CATEGORY_MAPPING[raw_cat]
        if class_counts[mapped_id] < target_per_class:
            hf_texts.append(clean_text(desc))
            hf_labels.append(mapped_id)
            class_counts[mapped_id] += 1
            
    if all(count >= target_per_class for count in class_counts.values()):
        break

print(f"Berhasil mengambil {len(hf_texts)} sampel dari Hugging Face.")

# =====================================================================
# 3. MENAMBAHKAN KOSAKATA STRUK & MERCHANT LOKAL INDONESIA (DOMAIN ADAPTATION)
# =====================================================================
# Penting agar model mengenali merchant lokal (Gojek, Kopi Kenangan, PLN, dll.)
LOCAL_INDONESIA_DATA = [
    # 0: Internet & Software
    ("telkomsel paket data internet bulanan", 0),
    ("indihome telkom pembayaran tagihan wifi", 0),
    ("biznet home fiber internet", 0),
    ("xl axiata kuota data", 0),
    ("adobe creative cloud figma github copilot", 0),
    ("niagahoster domain hosting cloud", 0),
    # 1: Client Meeting & F&B
    ("kopi kenangan americano es kopi susu", 1),
    ("starbucks coffee meeting klien", 1),
    ("janji jiwa fore coffee tuku", 1),
    ("warung makan nasi ayam bakar solaria", 1),
    ("gofood grabfood makan siang lembur", 1),
    ("hokben bakmi gm sate khas senayan", 1),
    # 2: Transportasi & Perjalanan
    ("gojek goride gocar antar klien", 2),
    ("grab grabcar grabbike transportasi", 2),
    ("pertamina pertalite pertamax shell bensin", 2),
    ("kai access tiket kereta api traveloka", 2),
    ("bluebird taksi e-toll mandiri parkir", 2),
    ("krl commuter line transjakarta", 2),
    # 3: Peralatan Kerja & ATK
    ("gramedia buku catatan pulpen kertas a4", 3),
    ("tokopedia shopee mouse keyboard logitech", 3),
    ("ibox kabel charger adaptor laptop", 3),
    ("fotokopi jilid dokumen materai 10000", 3),
    ("tinta printer epson ssd eksternal", 3),
    ("ikea ace hardware meja kursi kerja", 3),
    # 4: Lain-lain
    ("indomaret alfamart belanja harian sabun tisu", 4),
    ("pln token listrik prabayar pdam air", 4),
    ("apotek kimia farma halodoc obat vitamin", 4),
    ("bpjs kesehatan iuran laundry kiloan", 4),
    ("superindo belanja kebutuhan rumah tangga", 4),
    ("biaya admin bank transfer", 4),
]

# Gandakan bobot data lokal Indonesia (oversampling 30x) agar tidak kalah jumlah dari data global
local_texts, local_labels = [], []
for text, label in LOCAL_INDONESIA_DATA:
    for _ in range(30):
        local_texts.append(clean_text(text))
        local_labels.append(label)

# Gabungkan Dataset Publik + Dataset Lokal Indonesia
all_texts = np.array(hf_texts + local_texts)
all_labels = np.array(hf_labels + local_labels)

X_train, X_test, y_train, y_test = train_test_split(
    all_texts, all_labels, test_size=0.2, random_state=42, stratify=all_labels
)

# =====================================================================
# 4. MEMBANGUN & MELATIH END-TO-END SCIKIT-LEARN PIPELINE
# =====================================================================
print("\nMelatih Pipeline TfidfVectorizer + LogisticRegression...")

# Catatan penting untuk kompatibilitas skl2onnx StringTensorType:
# Gunakan analyzer='word' dan token_pattern standar agar ONNX StringNormalizer/Tokenizer bekerja mulus
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=2500,
        ngram_range=(1, 2),       # Unigram & Bigram (misal menangkap frasa "kopi susu", "kereta api")
        min_df=2,                 # Abaikan typo OCR langka yang hanya muncul 1 kali
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"[a-z0-9]+"
    )),
    ("clf", LogisticRegression(
        C=2.0,
        max_iter=500,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

# Evaluasi performa
y_pred = pipeline.predict(X_test)
print("\n=== Laporan Evaluasi Model ===")
print(classification_report(y_test, y_pred, target_names=CATEGORIES))

# =====================================================================
# 5. EKSPOR SELURUH PIPELINE KE SATU FILE ONNX (Input = String Mentah!)
# =====================================================================
# StringTensorType([None, 1]) artinya model menerima array 2D berisi String teks struk
initial_type = [("string_input", StringTensorType([None, 1]))]

onnx_model = convert_sklearn(
    pipeline,
    initial_types=initial_type,
    target_opset=15,
    options={id(pipeline.named_steps["clf"]): {"zipmap": False}}
)

output_dir = "model"
onnx_filename = os.path.join(output_dir, "gigakas_receipt_pipeline.onnx")
with open(onnx_filename, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"Sukses! Seluruh pipeline tersimpan dalam satu file: {onnx_filename}")
