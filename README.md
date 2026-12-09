# FireSense — Smart City Fire & Smoke Detection System

Sistem deteksi dini **api (`fire`)** dan **asap (`smoke`)** secara *real-time* berbasis **YOLOv8n**, dengan backend **FastAPI** dan antarmuka **Smart City Fire Command Center** yang mendukung input multi-mode (Live Camera, Upload Gambar, dan Simulasi Video).

---

## Fitur Utama

- **Deteksi Api & Asap Berbasis YOLOv8n**: Mengenali kelas `fire` dan `smoke` pada resolusi `640×640` dengan opsi **normalisasi CLAHE** agar selaras dengan preprocessing dataset latih.
- **Multi-Mode Input**:
  - **Live Camera**: Pemantauan *real-time* dari kamera perangkat/CCTV dengan dukungan ganti kamera (depan/belakang), snapshot manual, dan mode layar penuh.
  - **Upload Gambar**: Drag-and-drop gambar (`JPG`, `PNG`, `WEBP`, `BMP`) dengan analisis instan, kalibrasi threshold ulang, serta unduh gambar beranotasi.
  - **Upload Video**: Simulasi feed CCTV dari rekaman video (`MP4`, `WEBM`, `MOV`) dengan kontrol Play/Pause, timeline seeker, kecepatan (`0.5x`–`1.5x`), loop, dan deteksi frame-by-frame.
- **Sistem Early Warning**: Indikator status dinamis (`AMAN`, `WASPADA ASAP`, `BAHAYA KEBAKARAN`), *perimeter alert*, serta alarm suara otomatis berbasis Web Audio API (tanpa dependensi file audio eksternal).
- **Kalibrasi & Kontrol Real-Time**: Slider *confidence threshold* (`0.10`–`0.90`), interval sampling stream, toggle CLAHE, dan switcher endpoint API (*Hugging Face Cloud*, *Localhost*, atau URL kustom).
- **Telemetri, Log Insiden & Evaluasi Model**:
  - Grafik deteksi *real-time* (30 sampel terakhir) dan ringkasan sesi.
  - Log insiden dengan *auto-snapshot* bukti foto, filter tingkat ancaman, serta ekspor laporan ke **CSV** dan **JSON**.
  - Panel evaluasi model YOLOv8 menampilkan `mAP@0.50`, `mAP@0.50:0.95`, `Precision`, `Recall`, kurva training (Epoch 1–74), dan *Normalized Confusion Matrix*.

---

## Struktur Proyek

```text
Fire smoke detector/
├── main.py                      # FastAPI server (root, untuk Hugging Face Spaces Docker)
├── Dockerfile                   # Docker image backend (port 7860)
├── requirements.txt             # Dependensi Python
├── model/
│   └── best.pt                  # Bobot model YOLOv8n terlatih
├── backend/
│   ├── main.py                  # Mirror FastAPI server untuk struktur modular lokal
│   ├── Dockerfile               # Dockerfile backend (build dari root repo)
│   └── requirements.txt
├── frontend/
│   ├── index.html               # Antarmuka Smart City Command Center
│   ├── style.css                # Tema dark tactical dashboard
│   ├── script.js                # Logika kamera, upload gambar/video, alarm, grafik, & log
│   ├── server.js                # Static file server lokal (Node.js, port 3000)
│   ├── package.json             # Konfigurasi Vite
│   └── vercel.json              # Konfigurasi SPA rewrite Vercel
├── runs/detect/fire_smoke_detector/
│   ├── args.yaml                # Hyperparameter training
│   ├── results.csv              # Log metrik per epoch
│   └── weights/best.pt          # Model hasil training
├── prepare_data.py              # Preprocessing CLAHE + letterbox & konversi VOC -> YOLO
├── train.py                     # Skrip training & validasi YOLOv8
└── data.yaml                    # Konfigurasi dataset YOLO
```

---

## Evaluasi Model (`best.pt`)

Model dilatih menggunakan **YOLOv8n (Nano)** pada dataset *Fire & Smoke* (`1.596` gambar latih, `400` gambar validasi) dengan preprocessing **CLAHE (LAB L-channel)** + **letterbox 640×640**, berhenti melalui *early stopping* di **epoch 74** (terbaik di epoch 66):

| Metrik | Nilai | Keterangan |
|---|---|---|
| **mAP@0.50** | `64.3%` | Terbaik pada epoch 66 |
| **mAP@0.50:0.95** | `35.4%` | Terbaik pada epoch 64 |
| **Precision** | `69.1%` | Puncak `72.3%` (epoch 63) |
| **Recall** | `58.5%` | Puncak `58.5%` (epoch 74) |
| **Akurasi Kelas `fire`** | `0.61` | Dari *normalized confusion matrix* |
| **Akurasi Kelas `smoke`** | `0.62` | Dari *normalized confusion matrix* |

---

## Cara Menjalankan Secara Lokal

### 1. Menjalankan Backend (FastAPI — Port `7860`)

```bash
# Buat virtual environment (disarankan Python 3.10 / 3.11)
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Instal dependensi
pip install -r requirements.txt

# Jalankan server API
python main.py
```

Server berjalan di `http://localhost:7860` (dokumentasi interaktif Swagger tersedia di `http://localhost:7860/docs`).

### 2. Menjalankan Frontend (Port `3000` atau Vite)

```bash
cd frontend
node server.js
```

Buka `http://localhost:3000` di browser. Untuk menggunakan backend lokal, klik tombol **HF Cloud** di pojok kanan atas lalu pilih **Server Lokal (Port 7860)**.

Jika menggunakan Vite dev server:
```bash
cd frontend
npm install
npm run dev
```

---

## API Endpoints

| Method | Endpoint | Parameter / Keterangan |
|---|---|---|
| `GET` | `/` | Ringkasan layanan & daftar endpoint |
| `GET` | `/health` | Cek status server, model aktif, dan status fallback |
| `POST` | `/detect` | Form `file` + query opsional `conf_threshold` (`0.25`), `use_clahe` (`true`), `return_image` (`true`/`false`) |
| `GET` | `/model-info` | Metadata model (`model_path`, `imgsz`, `names`, `is_fallback`) |
| `GET` | `/metrics` | Metrik evaluasi, *confusion matrix*, dan riwayat training dari `results.csv` |

---

## Deployment

- **Backend (Hugging Face Spaces — Docker SDK)**: Push root repository (`Dockerfile`, `main.py`, `requirements.txt`, `model/best.pt`). Container mengekspos port `7860` dan otomatis memuat `/app/model/best.pt`.
- **Frontend (Vercel)**: Deploy direktori `frontend/` (otomatis terdeteksi sebagai proyek Vite dengan rewrite SPA dari `frontend/vercel.json`).

---

## Dataset & Training (Opsional)

Dataset asli berasal dari Kaggle: **https://www.kaggle.com/datasets/sekaabdul/fire-smoke-9-and-10**

1. Ekstrak folder `fire_smoke/`, `fire_smoke-9/`, dan `fire_smoke-10/` ke root proyek.
2. Jalankan persiapan dataset:
   ```bash
   python prepare_data.py
   ```
3. Validasi atau latih ulang model melalui `train.py`.
