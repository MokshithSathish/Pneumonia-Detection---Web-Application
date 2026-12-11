# PulmoScan AI — Chest X-Ray Pneumonia Screening Workstation

A full-stack medical imaging web application built with **Flask**, **TensorFlow/Keras (ResNet50)**, **OpenCV**, and **MongoDB Atlas**. PulmoScan AI screens chest X-ray radiographs for pneumonia, validates uploads against non-radiograph inputs, isolates user uploads and screening history per signed session, and exports an educational screening report.

> **Clinical Disclaimer:** This software is intended strictly for educational, research, and portfolio demonstration purposes. It is **not** a certified medical device and must not be used for medical diagnosis or treatment decisions without evaluation by a licensed physician or radiologist.

---

## Features

- **Clinical Navigation & Responsive Layout**: Sticky navigation bar (`Home`, `Screening`, `How It Works`, `About`) with live model/database status indicators and responsive desktop, tablet, and mobile support.
- **Licensed CC0 Demonstration Radiographs**: One-click **Normal** and **Pneumonia** sample buttons using anonymized CC0 public-domain radiographs from Wikimedia Commons (`static/samples/`).
- **Pre-Trained ResNet50 CNN Inference**: Loads `lung_detection_1.keras` (`Input(512, 512, 3)` → `ResNet50` → `Flatten` → `Dense(1024, relu)` → `Dense(1, sigmoid)`).
- **Multi-Stage Input Validation**:
  - Allowed file type enforcement (`png`, `jpg`, `jpeg`, `bmp`, `webp`), 16 MB upload size cap, 128 × 128px minimum resolution, and decompression-bomb guard.
  - Pillow image integrity and content-format verification (`Image.verify()`).
  - OpenCV Haar-cascade face rejection (`haarcascade_frontalface_default.xml`).
  - Chest X-ray heuristic pre-screening (aspect ratio `0.8–1.2`, brightness `40–200`, low color saturation / channel divergence, minimum contrast, and spatial structure check against uncorrelated noise). *Note: heuristic checks filter common non-X-ray inputs and are not foolproof.*
- **Clear Scores & Uncertainty Messaging**: Displays both `Pneumonia Score` and `No Pneumonia Score`, a visual `50%` threshold gauge, and threshold-proximity uncertainty guidance (`Borderline / High Uncertainty`, `Moderate Model Confidence`, or `High Model Confidence`).
- **Session Privacy & Access Control**:
  - Uploaded images are stored in a non-static private directory (`private_uploads/`) rather than `static/`.
  - Signed Flask session cookies (`HttpOnly`, `SameSite=Lax`, `SESSION_COOKIE_SECURE` auto-enabled when `FLASK_ENV=production`) store **only** the opaque session identifier (`sid`); file ownership and offline fallback history live server-side so `/uploads/<filename>` and `/history` remain restricted to the active user's session (`403` on unauthorized image requests).
- **Downloadable Educational Report**: Generates a self-contained HTML screening summary (`Download Educational Report`) and supports clean `Print / PDF` output.
- **Graceful MongoDB Persistence**: Logs session-scoped predictions (with UTC timestamps) to MongoDB (`pneumonia_db.predictions`) when configured, while running smoothly in offline mode if MongoDB is unavailable.

---

## Project Structure

```text
Pneumonia Detection - Web Application/
├── app.py                     # Flask backend, session privacy, validation & CNN inference
├── lung_detection_1.keras     # Pre-trained Keras 3 model (~294 MB, tracked via Git LFS)
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── .gitattributes             # Git LFS tracking rule for *.keras
├── .gitignore                 # Excludes .venv, .env, caches, and private_uploads
├── templates/
│   └── index.html             # Multi-section medical dashboard UI
├── static/
│   ├── favicon.svg                # PulmoScan AI emblem matching app branding
│   ├── css/
│   │   └── styles.css             # Navy, white & teal clinical styling + print/responsive CSS
│   ├── js/
│   │   └── app.js                 # Upload preview, demo loader, session history & report export
│   └── samples/
│       ├── sample_normal.jpg      # CC0 normal chest radiograph (Mikael Häggström)
│       └── sample_pneumonia.jpg   # CC0 viral pneumonia chest radiograph (Jmarchn)
└── private_uploads/
    └── .gitkeep               # Private, non-static upload storage (gitignored)
```

---

## Prerequisites

- **Python 3.14** (tested on Python 3.14.6 with TensorFlow 2.22.0 / Keras 3.16.0)
- **Git LFS** (required for `lung_detection_1.keras`, which exceeds GitHub's 100 MB standard file limit)
- **MongoDB** (optional — MongoDB Atlas or local MongoDB for persistent session history)

---

## Local Setup

1. **Ensure Git LFS is enabled** before cloning or pushing:
   ```powershell
   git lfs install
   ```

2. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` to set `MONGO_URI` and a strong random `FLASK_SECRET_KEY`.

5. **Run the application**:
   ```powershell
   python app.py
   ```
   Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Initializes session cookie and serves the PulmoScan AI workstation |
| `GET` | `/health` | Returns model readiness and MongoDB connectivity status |
| `GET` | `/history` | Returns up to 10 recent screenings scoped to the caller's session |
| `POST` | `/predict` | Validates `multipart/form-data` (`file`) and returns scores, uncertainty info, and result |
| `GET` | `/uploads/<filename>` | Serves uploaded radiographs **only** to the owning session (`403` otherwise) |

---

## Credits & Attribution

- **Developer:** Mokshith S — Full-Stack Enhancement, Session Security Hardening, and Clinical Dashboard UI
- **Contributors:** Original Project Authors — Base ResNet50 Model and Initial Flask Prototype
- **Sample Chest X-Rays (CC0 Public Domain, Wikimedia Commons):**
  - Normal Chest Radiograph: Mikael Häggström (`Normal posteroanterior (PA) chest radiograph (X-ray).jpg`)
  - Viral Pneumonia Radiograph: Jmarchn (`Viral pneumonia X-ray L.jpg`)
