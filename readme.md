# Semarang Business Recommendation API

API untuk merekomendasikan lokasi bisnis di Semarang menggunakan Hybrid Model (FCM + MLP). Proyek ini menggunakan FastAPI sebagai framework web dan TensorFlow untuk menjalankan model machine learning.

## Prasyarat
- **Python**: Versi 3.9, 3.10, atau 3.11 (Direkomendasikan 3.10).
- **Pip**: Package manager Python.

---

## 🚀 Cara Menjalankan Lokal (Universal/Linux/macOS)

Ikuti langkah-langkah berikut untuk menjalankan API di sistem operasi berbasis Unix (Linux/Mac):

1. **Clone atau Ekstrak Repositori**
   Pastikan semua file berikut ada di satu folder:
   - `main.py`
   - `requirements.txt`
   - `hybrid_model_fcm_mlp.keras` (Model)
   - `scaler_hybrid_mlp.pkl` (Scaler)
   - `Dataset_Jalan_Semarang_Imputasi (1).xlsx` (Dataset)
   - `folder_scaled/` (Folder berisi data fitur terskala)

2. **Buat Virtual Environment (Opsional tapi Direkomendasikan)**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependensi**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Jalankan API**
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

---

## 🪟 Panduan Khusus Windows

1. **Buka Terminal** (PowerShell atau Command Prompt).
2. **Masuk ke Direktori Proyek**
   ```powershell
   cd path\to\your\deployment_package-linux
   ```
3. **Buat & Aktifkan Virtual Environment**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
4. **Install Dependensi**
   ```powershell
   pip install -r requirements.txt
   ```
5. **Jalankan API**
   ```powershell
   uvicorn main:app --reload
   ```

---

## 🍎 Panduan Khusus macOS (Apple Silicon M1/M2/M3)

Jika Anda menggunakan Mac dengan chip Apple Silicon, terkadang TensorFlow memerlukan instalasi spesifik untuk akselerasi hardware, namun secara umum langkah berikut sudah cukup:

1. **Ikuti langkah Linux/Universal** di atas.
2. Jika ada masalah saat install `tensorflow`, gunakan:
   ```bash
   pip install tensorflow-macos tensorflow-metal
   ```
   (Biasanya `pip install tensorflow` sudah otomatis mendeteksi versi yang tepat sekarang).

---

## 🛠️ Penggunaan API

Setelah server berjalan (biasanya di `http://127.0.0.1:8000`), Anda bisa mengakses:

### 1. Cek Status (GET)
Buka browser dan akses: `http://127.0.0.1:8000/`

### 2. Dapatkan Rekomendasi (POST)
Gunakan aplikasi seperti **Postman**, **Insomnia**, atau `curl`.

**Endpoint:** `POST /api/recommend`

**Request Body (JSON):**
```json
{
    "street_name": "Siliwangi",
    "biz_type": "cafe"
}
```

**Daftar `biz_type` yang tersedia:**
`barbershop`, `bengkel`, `cafe`, `carwash`, `elektronik`, `fashion`, `fnb`, `gym`, `laundry`, `photostudio`, `salon`, `stationery`.

---

## 📂 Struktur Proyek
```text
.
├── main.py                     # Entry point FastAPI
├── requirements.txt            # Daftar library
├── hybrid_model_fcm_mlp.keras  # File model TensorFlow
├── scaler_hybrid_mlp.pkl       # Scaler Scikit-Learn
├── folder_scaled/              # Folder data pendukung
└── ...
```

## ⚠️ Troubleshooting
- **Error "ModuleNotFoundError":** Pastikan Anda sudah menjalankan `pip install -r requirements.txt` di dalam virtual environment yang aktif.
- **Port 8000 sudah terpakai:** Jalankan uvicorn di port lain: `uvicorn main:app --port 8001`.
- **File model tidak ditemukan:** Pastikan file `.keras` dan `.pkl` berada di root folder yang sama dengan `main.py`.
