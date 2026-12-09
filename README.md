# FireSense | Smart City Fire & Smoke Detection System

Sistem deteksi dini **api (`fire`)** dan **asap (`smoke`)** secara *real-time* berbasis **YOLOv8n**, dengan backend **FastAPI** dan antarmuka web **Command Center** bergaya sidebar dashboard yang mendukung input multi-mode (*Live Camera*, *Upload Gambar*, dan *Upload Video*).

---

## Fitur Utama

- **Deteksi Api & Asap Berbasis YOLOv8n**: Mengenali kelas `fire` dan `smoke` pada resolusi `640×640` dengan kotak deteksi bersih (label `FIRE` / `SMOKE`) serta opsi **normalisasi CLAHE** agar selaras dengan preprocessing dataset latih.
- **Antarmuka Sidebar Multi-Halaman**: Navigasi terstruktur terdiri dari **Ringkasan**, **Deteksi Visual** (*Live Camera*, *Upload Gambar*, *Upload Video*), **Log Insiden**, **Telemetri**, dan **Evaluasi Model**, responsif untuk desktop maupun mobile (*slide-over drawer*).
- **Multi-Mode Input**:
  - **Live Camera**: Pemantauan *real-time* dari kamera perangkat/CCTV dengan dukungan ganti kamera (depan/belakang), snapshot pratinjau instan, dan mode layar penuh.
  - **Upload Gambar**: Drag-and-drop gambar (`JPG`, `PNG`, `WEBP`, `BMP`) dengan analisis instan, kalibrasi ulang, serta unduh gambar beranotasi.
  - **Upload Video**: Simulasi feed CCTV (`MP4`, `WEBM`, `MOV`) dengan tombol **Deteksi Video** yang memindai sinkron mulai tepat dari detik `00:00` (pilihan interval `0.5` / `1.0` / `2.0` detik + progress bar), lalu memutar ulang mulus (`0.5x`–`1.5x`, *loop*, *seek bar*) dengan kotak deteksi tersinkronisasi tanpa tertinggal.
- **Sistem Early Warning**: Indikator status dinamis (`Aman`, `Waspada`, `Bahaya Kebakaran`), peringatan visual pada viewport, serta alarm suara otomatis berbasis Web Audio API (tanpa file audio eksternal).
- **Kalibrasi & Snapshot Instan**: Slider *Confidence Threshold* (`0.10`–`0.90`), toggle CLAHE, tombol **Snapshot** yang langsung membuka modal pratinjau & unduh `.jpg`, serta switcher endpoint API (*Hugging Face Cloud*, *Server Lokal*, atau URL kustom).
- **Telemetri, Log Insiden & Evaluasi Model**:
  - Grafik deteksi *real-time* (30 sampel terakhir) dan ringkasan sesi.
  - Log insiden dengan *auto-snapshot* bukti foto, filter tingkat ancaman, serta ekspor laporan ke **CSV** dan **JSON**.
  - Halaman **Evaluasi Model** menampilkan `mAP@0.50`, `mAP@0.50:0.95`, `Precision`, `Recall`, kurva training (Epoch 1–74), dan *Normalized Confusion Matrix*.

---

## Struktur Proyek

```text
Fire smoke detector/
├── main.py                      # FastAPI server (root, untuk Hugging Face Spaces Docker)
├── run_local.sh                 # Skrip peluncur cepat backend lokal di Linux (port 7860)
├── Dockerfile                   # Docker image backend (port 7860)
├── requirements.txt             # Dependensi Python (backend & pipeline data)
├── model/
│   └── best.pt                  # Bobot model YOLOv8n terlatih
├── backend/
│   ├── main.py                  # Mirror FastAPI server untuk struktur modular
│   ├── Dockerfile               # Dockerfile backend (build dari root repo)
│   └── requirements.txt
├── frontend/
│   ├── index.html               # Antarmuka FireSense Command Center
│   ├── style.css                # Tema dark dashboard responsif
│   ├── script.js                # Logika navigasi, kamera, upload gambar/video, alarm, grafik, & log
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

Model dilatih menggunakan **YOLOv8n (Nano)** pada dataset *Fire & Smoke* (`1.596` gambar latih, `400` gambar validasi; total `6.820` objek) dengan preprocessing **CLAHE (LAB L-channel)** + **letterbox 640×640**, berhenti melalui *early stopping* di **epoch 74** (terbaik di epoch 66):

| Metrik | Nilai | Keterangan |
|---|---|---|
| **mAP@0.50** | `64.3%` | Terbaik pada epoch 66 |
| **mAP@0.50:0.95** | `35.4%` | Terbaik pada epoch 64 |
| **Precision** | `69.1%` | Puncak `72.3%` (epoch 63) |
| **Recall** | `58.5%` | Puncak `58.5%` (epoch 66 & 74) |
| **Akurasi Kelas `fire`** | `0.61` | Dari *normalized confusion matrix* (`0%` tertukar dengan asap) |
| **Akurasi Kelas `smoke`** | `0.62` | Dari *normalized confusion matrix* (`0%` tertukar dengan api) |

> **Prioritas Metrik Keselamatan Kebakaran:** Untuk sistem deteksi dini kebakaran, **Recall** adalah metrik paling krusial karena melewatkan kebakaran nyata (*False Negative*) jauh lebih berbahaya daripada peringatan palsu (*False Positive*) yang masih dapat diverifikasi petugas melalui tampilan kamera. Slider **Confidence Threshold** di dashboard memudahkan penyesuaian keseimbangan antara *Recall* dan *Precision* sesuai kondisi lokasi.

---

## Cara Menjalankan Secara Lokal

### Prasyarat

- **Python 3.10 – 3.12** *(disarankan Python 3.11; versi pra-rilis seperti 3.14/3.15 mungkin belum memiliki prebuilt wheel untuk PyTorch/Ultralytics)*
- **Node.js 18+** *(untuk menjalankan frontend lokal)*
- **Docker** *(opsional, jika ingin menjalankan backend via container)*
- Bobot model `model/best.pt` sudah tersedia di repository sehingga tidak perlu training ulang.

### 1. Menjalankan Backend (FastAPI — Port `7860`)

Buka **Terminal 1** di root proyek, buat virtual environment, install dependensi, lalu jalankan server:

**Cara Cepat di Linux (dengan `uv` + skrip `run_local.sh`):**
```bash
# Buat virtual environment di folder home (disarankan jika proyek di partisi shared/NTFS)
mkdir -p ~/.venvs
uv venv --python 3.11 ~/.venvs/firesense
uv pip install --python ~/.venvs/firesense/bin/python -r requirements.txt

# Jalankan server backend lokal
bash run_local.sh
```

**Atau menggunakan `venv` bawaan Python (Linux / Windows):**
```bash
python3.11 -m venv .venv          # Windows: py -3.11 -m venv .venv
source .venv/bin/activate         # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

> **Catatan:**
> - `run_local.sh` otomatis mencari Python di `~/.venvs/firesense`, lalu `.venv`, lalu `python3`, dan menjalankan Uvicorn tanpa *auto-reload* agar tidak memindai puluhan ribu file dataset.
> - Jika perangkat memiliki GPU NVIDIA + CUDA (mis. RTX 2050), PyTorch otomatis menjalankan inferensi di GPU (~9 ms/frame, jauh lebih cepat dibanding CPU/cloud).
> - Jika ingin mengaktifkan *auto-reload* saat pengembangan kode backend, jalankan `UVICORN_RELOAD=true python main.py`.
> - Setelah aktif, buka `http://localhost:7860/health` untuk memastikan `"model_loaded": true` dan `"is_fallback": false`. Dokumentasi interaktif Swagger tersedia di `http://localhost:7860/docs`.

**Alternatif via Docker (tanpa setup Python lokal):**
```bash
docker build -t firesense-api .
docker run --rm -p 7860:7860 firesense-api
```

### 2. Menjalankan Frontend (Port `3000` atau Vite)

Buka **Terminal 2** *(biarkan backend di Terminal 1 tetap berjalan)*:

```bash
cd frontend
node server.js
```

Buka `http://localhost:3000` di browser.

Jika menggunakan Vite dev server:
```bash
cd frontend
npm install
npm run dev
```
Lalu buka URL yang ditampilkan Vite (default `http://localhost:5173`).

### 3. Menghubungkan Frontend ke Backend Lokal

Secara default, antarmuka mengarah ke **Hugging Face Cloud**. Untuk beralih ke server lokal:

1. Klik tombol **Atur API** di pojok kiri bawah sidebar.
2. Pilih preset **Server Lokal (Port 7860)** (`http://localhost:7860`).
3. Klik **Simpan & Uji Koneksi** hingga indikator di sidebar berubah hijau (`Aktif`).
4. Izinkan akses kamera di browser jika menggunakan mode **Live Camera**.

---

## API Endpoints

| Method | Endpoint | Parameter / Keterangan |
|---|---|---|
| `GET` | `/` | Ringkasan layanan & daftar endpoint |
| `GET` | `/health` | Cek status server, model aktif, kelas, dan status fallback |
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
