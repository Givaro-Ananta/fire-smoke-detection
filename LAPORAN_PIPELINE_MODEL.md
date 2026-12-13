---
title: "Laporan Teknis Pipeline Pembangunan Model, Deployment, dan Evaluasi Sistem Deteksi Api & Asap (FireSense)"
subtitle: "Dokumentasi End-to-End Berbasis YOLOv8n, FastAPI, Docker, Hugging Face Spaces, dan Vercel"
author: "Givaro Ananta"
date: "2026"
lang: id
---

# 1. Ringkasan Eksekutif

**FireSense** adalah sistem deteksi dini **api (`fire`)** dan **asap (`smoke`)** secara *real-time* berbasis visi komputer (*computer vision*) untuk mendukung pemantauan keamanan visual (*Smart City* / CCTV). Laporan ini mendokumentasikan secara menyeluruh seluruh tahapan *pipeline* pembangunan model—mulai dari akuisisi dan prapemrosesan data, alasan teknis pemilihan arsitektur dan konfigurasi pelatihan, strategi *deployment* ke infrastruktur *cloud* dan lokal, hingga evaluasi kuantitatif serta kualitatif hasil yang diperoleh.

Secara ringkas, konfigurasi dan capaian utama sistem dirangkum pada tabel berikut:

| Komponen | Spesifikasi / Hasil |
|---|---|
| **Nama Sistem** | FireSense — *Smart City Fire & Smoke Detection System* |
| **Arsitektur Model** | **YOLOv8n (Nano)** dengan *Transfer Learning* dari bobot pretrained COCO (`yolov8n.pt`) |
| **Ukuran Bobot Final** | `6,0 MB` (`model/best.pt`), resolusi input `640 × 640` piksel |
| **Dataset & Kelas** | Kaggle `sekaabdul/fire-smoke-9-and-10` — `1.996` gambar valid (`6.820` objek), 2 kelas: `fire`, `smoke` |
| **Prapemrosesan Kunci** | Validasi integritas file, **CLAHE** (CIELAB *L-channel*), *Letterbox* `640 × 640`, konversi Pascal VOC → YOLO |
| **Pelatihan Model** | GPU Google Colab (`AMP=true`), batch `16`, berhenti otomatis (*early stopping*, `patience=10`) di **Epoch 74** (`46,8 menit`); bobot terbaik di **Epoch 66** |
| **Capaian Evaluasi Utama** | **mAP@0.50: `64,33%`** (Ep 66) · **mAP@0.50:0.95: `35,38%`** (Ep 64) · **Precision: `69,09%`** (puncak `72,28%`) · **Recall: `58,49%`** (puncak `58,52%`) |
| **Separasi Antar Kelas** | Kesalahan klasifikasi silang `fire` vs `smoke` hanya `3` dari `1.392` objek validasi (`~0,2%`) |
| **Deployment Backend** | **Hugging Face Spaces (Docker SDK)** — FastAPI + Uvicorn (Port `7860`) di `https://givaro-fire-smoke-detector.hf.space` |
| **Deployment Frontend** | **Vercel** (Vite + SPA rewrite) — antarmuka *Command Center* (*Live Camera*, *Upload Gambar*, *Upload Video*) |
| **Opsi Operasional Lokal** | Skrip `run_local.sh` / Docker lokal (Port `7860`); mendukung GPU CUDA (`~9 ms/frame`) |

# 2. Latar Belakang & Tujuan Pembangunan Model

Deteksi kebakaran konvensional umumnya bergantung pada sensor fisik seperti detektor asap ionisasi/fotolistrik atau sensor panas (*thermal*). Meskipun efektif pada ruangan tertutup berukuran kecil, sensor fisik memiliki keterbatasan mendasar pada area terbuka, gudang berplafon tinggi, kawasan industri, dan pemantauan jalan/kota: partikel asap atau panas harus mencapai titik sensor terlebih dahulu sebelum alarm berbunyi, sehingga waktu respons menjadi lambat.

Pemanfaatan **deteksi objek berbasis *deep learning*** melalui kamera visual (CCTV/webcam) mengatasi keterbatasan tersebut dengan tujuan utama:

1. **Deteksi Dini Berbasis Visual (*Early Visual Detection*)**: Mengenali kemunculan titik api (`fire`) maupun gumpalan asap awal (`smoke`) secara langsung pada *frame* video sebelum kebakaran meluas.
2. **Kecepatan Inferensi *Real-Time***: Menggunakan model berparameter ringan agar mampu memproses umpan kamera secara kontinyu baik di server *cloud* berbasis CPU maupun perangkat lokal/GPU.
3. **Eskalasi Peringatan Terstruktur (*Early Warning*)**: Mengonversi hasil prediksi mentah menjadi tingkat ancaman operasional (`SAFE`, `WARNING` untuk asap, `CRITICAL` untuk api) lengkap dengan alarm audio, bukti *snapshot* otomatis, dan pencatatan log insiden.

# 3. Arsitektur Pipeline End-to-End

*Pipeline* pembangunan FireSense dibagi menjadi dua fase terintegrasi: **Fase 1 (Data, Training, & Evaluasi)** yang dijalankan secara *offline* untuk menghasilkan bobot terlatih `model/best.pt`, dan **Fase 2 (Deployment & Inferensi Real-Time)** yang mengemas model ke dalam layanan API terkontainerisasi dan menghubungkannya dengan aplikasi web *Command Center*.

![Arsitektur Pipeline Pembangunan Model dan Deployment FireSense](docs/pipeline_arsitektur.png){ width=100% }

# 4. Tahap 1 — Akuisisi Data & Pipeline Preprocessing

Seluruh alur persiapan data diotomatisasi melalui skrip `prepare_data.py` dan dikonfigurasi lewat `data.yaml`.

## 4.1 Sumber dan Statistik Dataset

Dataset bersumber dari repositori publik Kaggle: **`sekaabdul/fire-smoke-9-and-10`**. Struktur data mentah terdiri atas:

- Folder `fire_smoke/`: berisi **`126.938`** berkas anotasi format **Pascal VOC XML** (kumpulan anotasi induk).
- Folder `fire_smoke-9/`: berisi **`1.000`** citra mentah.
- Folder `fire_smoke-10/`: berisi **`1.000`** citra mentah.

Dari total `2.000` citra mentah yang dipasangkan terhadap master anotasi XML, dilakukan penyaringan ketat (*integrity check* dengan `cv2.imread`, verifikasi dimensi non-nol, serta keberadaan minimal satu objek beranotasi valid). Hasilnya diperoleh **`1.996` pasangan citra-label valid** (`4` berkas gugur karena tidak memiliki pasangan/anotasi valid), yang kemudian dibagi secara acak yang reproduksibel (`RANDOM_SEED = 42`) dengan rasio **80% Train : 20% Validation**:

| Pembagian (*Split*) | Jumlah Gambar | Objek `fire` (ID `0`) | Objek `smoke` (ID `1`) | Total Objek |
|---|---:|---:|---:|---:|
| **Train (80%)** | `1.596` | `3.338` | `2.090` | `5.428` |
| **Validation (20%)** | `400` | `859` | `533` | `1.392` |
| **Total** | **`1.996`** | **`4.197` (`61,5%`)** | **`2.623` (`38,5%`)** | **`6.820`** |

## 4.2 Tahapan Preprocessing dan Alasan Penggunaannya

Setiap tahap dalam `prepare_data.py` dirancang untuk menyelesaikan permasalahan spesifik pada citra kebakaran:

1. **Validasi Pasangan Citra & Anotasi (`validate_image` & `parse_voc_xml`)**
   - *Apa yang dilakukan*: Memastikan setiap berkas gambar dapat didekode oleh OpenCV, memiliki dimensi valid, memiliki pasangan berkas XML yang cocok, serta menyaring *bounding box* degeneratif (`w <= 0.001` atau `h <= 0.001`).
   - *Mengapa digunakan*: Mencegah kegagalan *dataloader* saat pelatihan dan membuang anotasi rusak/kosong yang dapat merusak gradien *box loss*.

2. **Normalisasi Pencahayaan CLAHE pada Ruang Warna CIELAB**
   - *Apa yang dilakukan*: Mengonversi citra dari `BGR` ke `CIELAB`, memisahkan kanal luminansi (`L`) dari kanal kromatik (`a`, `b`), menerapkan *Contrast Limited Adaptive Histogram Equalization* (**CLAHE**, `clipLimit = 2.0`, `tileGridSize = (8, 8)`) hanya pada kanal `L`, lalu mengembalikan ke ruang `BGR`.
   - *Mengapa digunakan*: Citra kebakaran memiliki variasi pencahayaan yang sangat ekstrem—mulai dari nyala api super-terang pada malam hari hingga gumpalan asap tipis berkontras rendah pada latar langit berawan. Penerapan CLAHE terbatas pada kanal `L` meningkatkan kontras lokal dan ketajaman tekstur asap/api tanpa menggeser rona warna (*hue*) khas oranye-merah api maupun abu-abu asap. Selain itu, fungsi identik (`apply_clahe`) juga diterapkan pada layanan inferensi `main.py` (`use_clahe=True` secara *default*) guna menjaga **paritas *train-serve*** (*train-serve parity*) sehingga distribusi input produksi selaras dengan data latih.

3. **Letterbox Resize ke `640 × 640` dengan Padding Abu-abu `114`**
   - *Apa yang dilakukan*: Mengubah ukuran citra secara proporsional mengikuti faktor skala `min(640/h, 640/w)` dengan interpolasi `INTER_LINEAR`, lalu menempatkannya di tengah kanvas `640 × 640` berwarna abu-abu netral (`RGB 114, 114, 114`).
   - *Mengapa digunakan*: Mempertahankan **rasio aspek asli** citra sehingga geometri nyala api dan pola kepulan asap tidak mengalami distorsi (*stretching*), sekaligus menyesuaikan input *native* arsitektur YOLOv8 (`640 × 640`). Nilai padding `114` merupakan standar konvensi YOLO yang netral terhadap aktivasi *batch normalization*.

4. **Konversi Koordinat Pascal VOC XML ke Format YOLO TXT**
   - *Apa yang dilakukan*: Menyesuaikan koordinat absolut `(xmin, ymin, xmax, ymax)` dengan skala *resize* dan offset padding `(pad_left, pad_top)`, lalu menormalisasi menjadi `(class_id, cx, cy, w, h)` pada rentang `[0, 1]`.
   - *Mengapa digunakan*: Memastikan kesesuaian presisi posisi *bounding box* pasca-*letterbox* dengan format standar *dataloader* Ultralytics YOLOv8.

## 4.3 Karakteristik Distribusi Label & Geometri Objek

Visualisasi distribusi label pada himpunan latih (`labels.jpg`) memperlihatkan dua pola penting yang memengaruhi perilaku model:

![Distribusi Kelas, Posisi Pusat, dan Ukuran Bounding Box Dataset Latih](runs/detect/fire_smoke_detector/labels.jpg){ width=68% }

- **Ketidakseimbangan Kelas Moderat**: Kelas `fire` (`3.338` instans; `61,5%`) lebih dominan dibanding `smoke` (`2.090` instans; `38,5%`), namun rasio `~1,6 : 1` masih tergolong sehat untuk dilatih tanpa *oversampling* agresif.
- **Dominasi Objek Berukuran Kecil**: Grafik korelogram *width* vs *height* (kanan bawah) menunjukkan konsentrasi padat pada rentang lebar dan tinggi `< 0,15` dari ukuran kanvas. Hal ini mencerminkan kondisi pemantauan nyata—titik api awal sering kali tampak kecil di kejauhan—yang sekaligus menjelaskan mengapa lokalisasi ketat (*mAP@0.50:0.95*) jauh lebih menantang dibanding *mAP@0.50*.

# 5. Tahap 2 — Pemilihan Arsitektur Model & Pipeline Training

## 5.1 Mengapa YOLOv8n (Nano) dan Transfer Learning Dipilih?

Model dibangun menggunakan **Ultralytics YOLOv8n (Nano)** dengan inisialisasi bobot *pretrained* COCO (`yolov8n.pt`, `6,3 MB`). Alasan pemilihan arsitektur ini didasarkan pada pertimbangan teknis dan kebutuhan produksi berikut:

1. **Detektor *Single-Stage Anchor-Free***: YOLOv8 memadukan *backbone* CSPDarknet dengan blok `C2f`, *neck* `PAN-FPN` untuk fusi fitur multi-skala (penting bagi objek api kecil hingga kepulan asap besar), serta *decoupled anchor-free head* yang memisahkan cabang klasifikasi dan regresi kotak. Pendekatan *anchor-free* sangat sesuai untuk api dan asap yang bentuknya amorf (tidak kaku seperti kendaraan atau kotak tetap) serta menghilangkan ketergantungan pada *tuning* manual *anchor box*.
2. **Bobot Sangat Ringan & Latensi Rendah**: Varian Nano menghasilkan berkas bobot final **`model/best.pt` sebesar hanya `6,0 MB`**. Dibandingkan detektor *two-stage* (seperti Faster R-CNN) atau varian YOLO berukuran lebih besar (`m`/`l`/`x`), YOLOv8n tetap mampu berjalan stabil pada **CPU *cloud* gratis (Hugging Face Spaces)** dan mencapai kecepatan **`~9 ms/frame`** pada GPU lokal (seperti NVIDIA RTX 2050), memenuhi syarat pemantauan *real-time*.
3. **Efektivitas *Transfer Learning* dari COCO**: Karena himpunan latih berisi `1.596` citra, memulai pelatihan dari fitur visual generik yang telah dipelajari pada dataset COCO (tepi, tekstur, gradien warna, struktur spasial) secara signifikan mempercepat konvergensi dan menekan risiko *overfitting* dibandingkan melatih dari bobot acak (*from scratch*).

## 5.2 Konfigurasi Pelatihan & Hyperparameter

Pelatihan dijalankan pada lingkungan **Google Colab GPU** (`device: '0'`, terekam pada berkas konfigurasi `args.yaml` di direktori hasil *training*) dengan rincian konfigurasi dan alasan pemilihannya sebagai berikut:

| Parameter | Nilai | Alasan Teknis Penggunaan |
|---|---|---|
| **Model Awal** | `yolov8n.pt` (`pretrained: true`) | *Transfer learning* untuk konvergensi cepat dan generalisasi optimal |
| **Resolusi Input (`imgsz`)** | `640 × 640` | Selaras dengan output *letterbox* `prepare_data.py`; optimal untuk objek kecil–sedang |
| **Batch Size & Workers** | `batch = 16`, `workers = 2` | Menjaga kestabilan estimasi *BatchNorm* sekaligus aman pada batas VRAM GPU Colab |
| **Presisi Campuran (`amp`)** | `true` (FP16/FP32) | Mempercepat waktu *training* per epoch dan menghemat konsumsi memori GPU tanpa penurunan akurasi berarti |
| **Target Epoch & Early Stopping** | `epochs = 100`, `patience = 10` | Menghentikan pelatihan otomatis jika metrik validasi stagnan 10 epoch berturut-turut; berhenti di **Epoch 74** (`46,8 menit`) untuk mencegah *overfitting* |
| **Optimizer & LR Schedule** | `optimizer: auto`, `warmup = 3.0 ep`, `weight_decay = 0.0005` | Pemanasan gradien awal (Epoch 1–3, LR naik hingga `0.00163`) lalu peluruhan linear menuju `0.00046` pada Epoch 74 |
| **Bobot Fungsi Loss** | `box = 7.5`, `cls = 0.5`, `dfl = 1.5` | Kombinasi CIoU (`box`), BCE (`cls`), dan Distribution Focal Loss (`dfl`) untuk ketajaman tepi kotak deteksi |
| **Reproduksibilitas** | `seed = 0`, `deterministic = true` | Menjaga konsistensi hasil eksperimen antar eksekusi |
| **IoU Evaluasi (`iou`)** | `0.7` | Ambang batas *Non-Maximum Suppression* (NMS) untuk mengurangi kotak bertumpuk |

## 5.3 Strategi Augmentasi Data dan Alasan Domain-Spesifik

Agar model tangguh menghadapi variasi kondisi kamera di lapangan, *pipeline* pelatihan mengaktifkan serangkaian augmentasi daring (*online augmentation*) berikut:

- **Mosaic (`mosaic = 1.0`, `close_mosaic = 10`)**: Menggabungkan 4 gambar menjadi satu kanvas komposit untuk memperkaya variasi konteks latar dan melatih deteksi api/asap berukuran kecil. Augmentasi mosaic dimatikan pada 10 epoch terakhir (`close_mosaic = 10`) agar model menyesuaikan diri kembali ke distribusi gambar tunggal alami.
- **Transformasi Warna HSV (`hsv_h = 0.015`, `hsv_s = 0.7`, `hsv_v = 0.4`)**: Variasi saturasi (`0.7`) dan kecerahan (`0.4`) dibuat cukup besar untuk mensimulasikan kondisi siang terik, sore, malam, dan cuaca berkabut; sebaliknya pergeseran rona (`hsv_h`) dibatasi sangat sempit (`0.015`) agar warna khas nyala api (merah-oranye-kuning) tidak berubah menjadi warna tidak realistis.
- **Geometri & Fisika Domain (`translate = 0.1`, `scale = 0.5`, `fliplr = 0.5`, `flipud = 0.0`)**: Pergeseran, penskalaan, dan pencerminan horizontal (`fliplr`) aman diterapkan. **Pencerminan vertikal (`flipud`) sengaja dinonaktifkan (`0.0`)** karena secara fisik asap dan lidah api selalu bergerak naik akibat gaya apung konveksi—citra terbalik tidak mewakili skenario nyata.
- **RandAugment & Random Erasing (`auto_augment = randaugment`, `erasing = 0.4`)**: Menutup sebagian kecil area citra secara acak untuk melatih ketahanan model terhadap oklusi parsial (misalnya api/asap yang sebagian tertutup tiang, gedung, atau pepohonan).

# 6. Tahap 3 — Arsitektur Deployment & Operasionalisasi Sistem

## 6.1 Strategi *Decoupled Deployment* (Deploy ke Mana?)

FireSense mengadopsi arsitektur **terpisah (*decoupled client-server*)** yang memisahkan lapisan inferensi *deep learning* (Backend) dari lapisan antarmuka pengguna (Frontend). Distribusi lingkungan produksi dan lokal dirangkum sebagai berikut:

| Lapisan Sistem | Platform Target | Alamat / Artefak | Teknologi Utama |
|---|---|---|---|
| **Backend Inference API (Produksi)** | **Hugging Face Spaces (Docker SDK)** | `https://givaro-fire-smoke-detector.hf.space` (Port `7860`) | Python `3.10-slim`, FastAPI, Uvicorn, OpenCV, Ultralytics YOLOv8, `model/best.pt` |
| **Frontend Command Center (Produksi)** | **Vercel** | Direktori `frontend/` (`vercel.json` SPA rewrite) | HTML5, CSS3, Vanilla JS, Vite 5, HTML5 Canvas, Web Audio API |
| **Backend Lokal / On-Premise** | **Server Lokal / Edge PC** | `http://localhost:7860` (`run_local.sh` atau `Dockerfile`) | Python 3.11 (`~/.venvs/firesense`), akselerasi otomatis NVIDIA CUDA GPU (`~9 ms/frame`) |
| **Frontend Lokal (Pengembangan)** | **Node.js / Vite Dev Server** | `http://localhost:3000` (`server.js`) atau `5173` (Vite) | Static server lokal dengan fitur *API Switcher* dinamis |
| **Repositori Kode** | **GitHub** | `github.com/Givaro-Ananta/fire-smoke-detection` | Integrasi CI/CD *push-to-deploy* |

## 6.2 Mengapa Platform & Teknologi Deployment Ini Digunakan?

1. **Mengapa Backend di-deploy ke Hugging Face Spaces (Docker SDK)?**
   - Paket inferensi PyTorch + Ultralytics + OpenCV + bobot model membutuhkan ruang memori dan ukuran *image* container yang melampaui batas ketat platform *serverless* umum (seperti Vercel Serverless Functions yang dibatasi ukuran bundle dan *timeout* eksekusi singkat).
   - **Hugging Face Spaces (Docker SDK)** menyediakan kontainer persisten gratis khusus beban kerja AI/ML pada port standar `7860`, sehingga model `best.pt` cukup dimuat **satu kali saat container menyala** melalui *FastAPI lifespan* tanpa *cold-load* pada setiap permintaan deteksi.
2. **Mengapa Menggunakan Docker (`Dockerfile`)?**
   - Menjamin portabilitas dan konsistensi dependensi sistem tingkat OS—khususnya library OpenCV `libgl1` dan `libglib2.0-0` di atas base image ringan `python:3.10-slim`—sehingga perilaku container di mesin lokal identik 100% dengan *cloud*.
3. **Mengapa Menggunakan FastAPI + Uvicorn?**
   - Menyediakan performa asinkron tinggi untuk unggahan *multipart image*, validasi parameter otomatis (`conf_threshold` dibatasi `0.05–0.95`, validasi *content-type* gambar), CORS terbuka bagi lintas-domain Vercel, dokumentasi interaktif Swagger (`/docs`), serta mekanisme *fallback* model yang aman jika path bobot berubah.
4. **Mengapa Frontend di-deploy ke Vercel?**
   - Menyajikan aset statis antarmuka melalui jaringan CDN global berlatensi rendah dengan **sertifikat HTTPS otomatis**. HTTPS merupakan prasyarat wajib pada browser modern agar API kamera (`getUserMedia()`) dapat mengakses **Live Camera** perangkat pengguna.
   - Konfigurasi `frontend/vercel.json` melakukan *SPA rewrite* (`/(.*) -> /index.html`) sehingga navigasi halaman berjalan mulus.

## 6.3 Spesifikasi Layanan API & Alur Inferensi Real-Time

Backend `main.py` menyediakan 5 endpoint utama:

| Method | Endpoint | Fungsi & Parameter Utama |
|---|---|---|
| `GET` | `/` | Ringkasan layanan, versi API (`2.0.0`), dan daftar endpoint |
| `GET` | `/health` | Pemeriksaan kesehatan layanan (`model_loaded`, `is_fallback`, `model_path`, daftar kelas) |
| `POST` | `/detect` | Inferensi utama: unggahan `file` + query `conf_threshold` (default `0.25`), `use_clahe` (default `true`), `return_image` (default `true`) |
| `GET` | `/model-info` | Metadata model aktif (`imgsz: 640`, `task: detect`, pemetaan nama kelas) |
| `GET` | `/metrics` | Metrik evaluasi, *normalized confusion matrix*, dan riwayat training dinamis dari `results.csv` |

**Optimasi Kinerja pada Pipeline Inferensi:**

- **Mode Streaming Ringan (`return_image=false`)**: Saat mode **Live Camera** berjalan (interval *polling* default `150 ms`), frontend mengirim `return_image=false` sehingga server tidak perlu mengodekan ulang gambar beranotasi ke Base64 JPEG. Server cukup mengembalikan koordinat JSON `bbox`, lalu frontend menggambar kotak deteksi langsung di atas elemen HTML5 Canvas—menghemat *bandwidth* dan memangkas latensi secara signifikan.
- **Mode Unggah Video Tersinkronisasi**: Memindai berkas video (`MP4`/`WEBM`/`MOV`) mulai tepat dari `00:00` pada interval pilihan (`0.5s` / `1.0s` / `2.0s`), lalu memutar ulang secara mulus bersama *overlay* kotak deteksi tersinkronisasi.
- **Aturan Eskalasi *Early Warning*** (`compute_alert_level`):
  - `CRITICAL` (**Bahaya Kebakaran**): jika terdeteksi minimal 1 objek `fire`.
  - `WARNING` (**Waspada**): jika tidak ada `fire`, namun terdeteksi minimal 1 objek `smoke`.
  - `SAFE` (**Aman**): jika tidak ada deteksi melewati ambang batas *confidence*.
- **Fleksibilitas Koneksi (*API Switcher*)**: Pengguna dapat berpindah secara instan di antarmuka antara *Hugging Face Cloud*, *Server Lokal (`localhost:7860`)*, atau URL server privat tanpa mengubah kode sumber.

# 7. Tahap 4 — Hasil yang Diperoleh & Evaluasi Model

## 7.1 Ringkasan Metrik Evaluasi

Pelatihan berjalan selama **74 epoch** (`2.806,95 detik` ≈ `46,8 menit`) sebelum dihentikan otomatis oleh mekanisme *early stopping* (`patience=10`). Model terbaik (`best.pt`) dicapai pada **Epoch 66** berdasarkan komposit *fitness* Ultralytics (kombinasi `0.1 × mAP@0.50 + 0.9 × mAP@0.50:0.95`).

| Metrik Evaluasi | Nilai pada `best.pt` (Ep 66) | Puncak Sepanjang Training | Keterangan |
|---|---:|---:|---|
| **mAP@0.50** | **`64,33%`** | `64,33%` (Ep 66) | Akurasi rata-rata deteksi pada ambang overlap IoU ≥ 0,50 |
| **mAP@0.50:0.95** | `34,98%` | **`35,38%`** (Ep 64) | Rata-rata mAP ketat pada rentang IoU 0,50 hingga 0,95 |
| **Precision (B)** | **`69,09%`** | `72,28%` (Ep 63) | Proporsi prediksi positif yang benar-benar api/asap |
| **Recall (B)** | **`58,49%`** | `58,52%` (Ep 74) | Proporsi objek api/asap nyata yang berhasil tertangkap |
| **F1-Score Maksimum** | **`0,62`** (pada `conf = 0,299`) | — | Titik keseimbangan harmonik terbaik Precision & Recall |
| **AP@0.50 Kelas `fire`** | **`62,6%`** | — | Evaluasi kurva PR validasi final (`BoxPR_curve.png`) |
| **AP@0.50 Kelas `smoke`** | **`64,6%`** | — | Evaluasi kurva PR validasi final (`BoxPR_curve.png`) |

> *Catatan teknis*: Nilai `mAP@0.50` sebesar `64,33%` berasal dari pencatatan validasi epoch 66 pada `results.csv`, sedangkan evaluasi ulang pasca-pelatihan pada plot `BoxPR_curve.png` mencatat `63,6%` (`fire: 62,6%`, `smoke: 64,6%`) akibat perbedaan minor pada interpolasi evaluasi akhir bobot `best.pt`.

## 7.2 Progres Pelatihan & Konvergensi Loss (Epoch 1–74)

Perkembangan metrik dan penurunan *loss* pada tonggak epoch kunci (bersumber langsung dari `results.csv`):

| Epoch | Waktu | Train Box | Val Box | Val Cls | Prec. | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0,7 mnt` | `1,5668` | `1,8046` | `2,5002` | `28,26%` | `38,92%` | `22,84%` | `9,69%` |
| 10 | `6,5 mnt` | `1,5320` | `1,7320` | `1,8540` | `60,68%` | `44,71%` | `48,77%` | `23,63%` |
| 20 | `12,7 mnt` | `1,4422` | `1,6145` | `1,5584` | `63,42%` | `53,45%` | `57,57%` | `29,47%` |
| 35 | `22,2 mnt` | `1,3501` | `1,5748` | `1,5043` | `62,52%` | `56,50%` | `60,45%` | `31,08%` |
| 50 | `31,6 mnt` | `1,2857` | `1,5833` | `1,3965` | `68,76%` | `54,97%` | `63,09%` | `33,26%` |
| 63 | `39,9 mnt` | `1,2160` | `1,5569` | `1,3838` | **`72,28%`** | `54,83%` | `63,91%` | `34,72%` |
| 64 | `40,5 mnt` | `1,2177` | `1,5548` | `1,3700` | `69,45%` | `56,49%` | `63,66%` | **`35,38%`** |
| **66** | **`41,8 mnt`** | `1,2046` | `1,5670` | `1,3763` | **`69,09%`** | **`58,49%`** | **`64,33%`** | `34,98%` |
| 74 | `46,8 mnt` | `1,1534` | `1,5736` | `1,3841` | `64,36%` | **`58,52%`** | `62,62%` | `34,74%` |

![Kurva Loss dan Metrik Pelatihan serta Validasi YOLOv8n (Epoch 1–74)](runs/detect/fire_smoke_detector/results.png){ width=98% }

**Analisis Kurva Pembelajaran:**

- **Konvergensi Stabil**: Seluruh *training loss* (`box`, `cls`, `dfl`) menurun secara konsisten dari Epoch 1 hingga Epoch 74 (`train/cls_loss` turun `57%` dari `2,470` menjadi `1,061`).
- **Tepat Waktu Menghentikan Overfitting**: Pada sisi validasi, `val/box_loss` dan `val/dfl_loss` mulai melandai (*plateau*) setelah Epoch 50–64 (`~1,55–1,57`) dan sedikit naik di Epoch 70–74. Keputusan *early stopping* pada Epoch 74 terbukti tepat untuk mempertahankan bobot terbaik Epoch 66 sebelum model mengalami *overfitting* terhadap himpunan latih.

## 7.3 Analisis Kurva Precision-Recall, F1-Confidence, & Trade-off Keselamatan

![Precision-Recall Curve Validasi Final](runs/detect/fire_smoke_detector/BoxPR_curve.png){ width=76% }

![F1-Confidence Curve Validasi Final](runs/detect/fire_smoke_detector/BoxF1_curve.png){ width=76% }

- **Performa Seimbang Antar Kelas**: Meskipun jumlah objek `smoke` di dataset lebih sedikit dibanding `fire`, kelas `smoke` justru mencatat AP@0.50 sedikit lebih tinggi (`0,646`) dibandingkan `fire` (`0,626`). Hal ini karena gumpalan asap umumnya memiliki luas piksel lebih besar dan lebih mudah dilokalisasi dibanding percikan/lidah api berukuran kecil yang sering terpecah menjadi banyak kotak berdekatan.
- **Kalibrasi *Confidence Threshold* untuk Keselamatan Kebakaran**:
  - Berdasarkan *F1-Confidence Curve*, skor F1 puncak (`0,62`) dicapai pada `conf = 0,299`.
  - Berdasarkan *Precision-Confidence Curve* (`BoxP_curve.png`), Precision mencapai `1,00` pada `conf = 0,898`; sedangkan pada *Recall-Confidence Curve* (`BoxR_curve.png`), Recall maksimum mencapai `0,87` saat `conf` mendekati `0`.
  - Dalam domain deteksi kebakaran (*safety-critical*), **False Negative** (melewatkan kebakaran nyata) membawa risiko jauh lebih fatal dibanding **False Positive** (peringatan palsu yang dapat diverifikasi cepat oleh operator melalui tampilan CCTV). Oleh karena itu, sistem menetapkan *default threshold* produksi pada **`0,25`**—sedikit di bawah puncak F1 `0,299` untuk meningkatkan sensitivitas (*Recall*)—serta menyediakan *slider* kalibrasi langsung (`0,10–0,90`) di dashboard FireSense agar operator dapat menyesuaikan dengan karakteristik lingkungan lokasi.

## 7.4 Analisis Confusion Matrix

![Confusion Matrix Validasi (Jumlah Objek Absolut)](runs/detect/fire_smoke_detector/confusion_matrix.png){ width=72% }

![Normalized Confusion Matrix Validasi](runs/detect/fire_smoke_detector/confusion_matrix_normalized.png){ width=72% }

Dari total `1.392` objek *ground-truth* pada himpunan validasi (`859 fire` dan `533 smoke`), *confusion matrix* mengungkap temuan kunci sebagai berikut:

| Kelas Ground-Truth | Prediksi `fire` | Prediksi `smoke` | Terlewat (`background` / FN) | Akurasi Deteksi Kelas |
|---|---:|---:|---:|---:|
| **`fire` (`859` objek)** | **`524`** (`61%`) | `2` (`~0,2%`) | `333` (`39%`) | **`0,61`** |
| **`smoke` (`533` objek)** | `1` (`~0,2%`) | **`328`** (`62%`) | `204` (`38%`) | **`0,62`** |
| **`background` (FP)** | `299` (`68%` FP) | `138` (`32%` FP) | — | Total FP: `437` |

**Interpretasi Mendalam:**

1. **Separasi Kelas `fire` vs `smoke` Hampir Sempurna**: Dari `1.392` objek, hanya **`3` objek (`~0,2%`)** yang tertukar antara api dan asap (`2` api diprediksi asap, `1` asap diprediksi api; muncul sebagai `0,00` pada matriks ternormalisasi). Artinya fitur visual untuk membedakan nyala api dari asap telah dipelajari dengan sangat solid oleh model.
2. **Sumber Utama Kesalahan Adalah Interaksi dengan `background`**:
   - *False Negative* (`39%` pada `fire`, `38%` pada `smoke`) sebagian besar terjadi pada kobaran api berjarak jauh/sangat kecil, bara tertutup asap pekat, atau asap tipis transparan yang menyatu dengan warna langit.
   - *False Positive* dari `background` (`299` untuk `fire` dan `138` untuk `smoke`) umumnya berasal dari objek berkilau terang/oranye (lampu, pantulan cahaya) atau kotak deteksi berlebih di sekitar insiden kebakaran yang kompleks.

## 7.5 Evaluasi Kualitatif pada Citra Validasi

Hasil prediksi visual pada *batch* validasi (`val_batch0_pred.jpg`) memperlihatkan bahwa model mampu melokalisasi kejadian api dan asap secara simultan (*multi-object detection*) baik pada skenario siang hari, malam hari, area perkotaan, kawasan industri, maupun kebakaran lahan/hutan dengan tingkat kepercayaan berkisar `0,3–0,9`:

![Contoh Hasil Deteksi Kualitatif Model pada Himpunan Validasi](runs/detect/fire_smoke_detector/val_batch0_pred.jpg){ width=94% }

# 8. Keterbatasan Saat Ini & Rekomendasi Pengembangan

Berdasarkan hasil evaluasi empiris di atas, berikut keterbatasan yang teridentifikasi beserta langkah peningkatan yang disarankan untuk iterasi versi berikutnya:

1. **Penambahan *Hard Negative Samples* (Menekan *False Positive* Background)**
   - *Temuan*: Terdapat `437` prediksi *False Positive* dari `background` (terutama `fire`: `299`).
   - *Rekomendasi*: Menambahkan citra negatif tanpa kebakaran (*background-only images*) seperti matahari terbenam, lampu jalan/kendaraan oranye, awan tebal, dan kabut pagi sebesar `10–15%` dari total dataset latih agar model belajar membedakan sumber cahaya non-api.
2. **Peningkatan Deteksi Objek Kecil (*Small-Object Recall*)**
   - *Temuan*: `~38–39%` objek kecil/teroklusi masih lolos sebagai `background`.
   - *Rekomendasi*: Memperluas dataset dengan variasi jarak jauh, mencoba resolusi latih lebih tinggi (`imgsz = 800` atau `960`), atau melakukan komparasi eksperimen terhadap **YOLOv8s** / **YOLO11n** guna mengevaluasi tambahan *Recall* terhadap anggaran latensi.
3. **Penyaringan Temporal Multi-Frame (*Temporal Persistence Filtering*)**
   - *Temuan*: Pada *streaming* CCTV, gangguan satu *frame* sesaat dapat memicu bunyi alarm.
   - *Rekomendasi*: Menerapkan aturan konfirmasi temporal pada sisi aplikasi—misalnya memicu alarm `CRITICAL` hanya jika api terdeteksi konsisten pada `≥ 2` atau `3` *frame* berurutan—guna menekan alarm palsu secara drastis tanpa mengorbankan kecepatan respons dini.
4. **Optimasi Format Inferensi Produksi (ONNX Runtime / TensorRT)**
   - *Rekomendasi*: Mengekspor `model/best.pt` ke format **ONNX** (untuk percepatan CPU di Hugging Face Spaces) atau **TensorRT FP16** (untuk server GPU/Jetson *edge*) guna memangkas waktu inferensi dan penggunaan memori lebih jauh.

# 9. Kesimpulan

*Pipeline* pembangunan model **FireSense** telah berhasil diimplementasikan secara menyeluruh mulai dari kurasi `1.996` citra (`6.820` objek), prapemrosesan **CLAHE CIELAB + Letterbox `640 × 640`** yang konsisten antara pelatihan dan inferensi, pelatihan berbasis *transfer learning* **YOLOv8n** dengan augmentasi sadar-domain hingga mencapai **`mAP@0.50 = 64,33%`**, **`Precision = 69,09%`**, **`Recall = 58,49%`**, dan kesalahan silang antar kelas hanya **`~0,2%`**. Dengan arsitektur *deployment* terpisah—**Backend FastAPI + Docker di Hugging Face Spaces** dan **Frontend Command Center di Vercel** ditambah dukungan eksekusi lokal berakselerasi GPU—model berukuran ringan (`6,0 MB`) ini siap beroperasi secara *real-time* untuk pemantauan deteksi dini api dan asap.
