from collections import OrderedDict, deque
from datetime import datetime, timezone
import logging
import os
import secrets
import threading
import uuid

import cv2
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory, session
from flask_cors import CORS
import numpy as np
from PIL import Image, UnidentifiedImageError
import pymongo
from pymongo.errors import PyMongoError
from tensorflow.keras.models import load_model  # type: ignore
from tensorflow.keras.preprocessing.image import img_to_array  # type: ignore
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Private non-static directory so uploaded images are never exposed under /static/
UPLOAD_FOLDER = os.path.join(BASE_DIR, "private_uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG", "BMP", "WEBP"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MB
MIN_IMAGE_DIMENSION = 128
Image.MAX_IMAGE_PIXELS = 25_000_000  # Guard against decompression bombs

# Heuristic pre-screening thresholds (catches common non-X-ray inputs; not foolproof)
MAX_MEAN_SATURATION = 35.0
MAX_SATURATED_PIXEL_FRACTION = 0.20
MAX_MEAN_CHANNEL_DIFF = 25.0
MIN_GRAYSCALE_STD = 18.0
MIN_STRUCTURE_SMOOTH_RATIO = 0.70

MAX_TRACKED_SESSIONS = 1000
MAX_FILES_PER_SESSION = 50
MAX_HISTORY_PER_SESSION = 10

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "").strip() or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["SESSION_COOKIE_NAME"] = "pulmoscan_session"
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

is_production = os.getenv("FLASK_ENV", "development").strip().lower() == "production"
secure_cookie_env = os.getenv("SESSION_COOKIE_SECURE", "").strip().lower()
app.config["SESSION_COOKIE_SECURE"] = (
    secure_cookie_env == "true" if secure_cookie_env in {"true", "false"} else is_production
)

raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://127.0.0.1:5000,http://localhost:5000",
)
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
CORS(app, origins=allowed_origins, supports_credentials=True)

# Server-side bounded session store: keeps ONLY the session ID in the browser cookie
_session_lock = threading.Lock()
_session_store: OrderedDict[str, dict] = OrderedDict()

# ---------------- MongoDB Connection ---------------- #
MONGO_URI = os.getenv("MONGO_URI", "").strip()
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "pneumonia_db").strip()
MONGO_COLLECTION_NAME = os.getenv("MONGO_COLLECTION_NAME", "predictions").strip()

mongo_client = None
collection = None
mongo_status_message = "MONGO_URI not configured"

if MONGO_URI:
    try:
        mongo_client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        mongo_client.admin.command("ping")
        db = mongo_client.get_database(MONGO_DB_NAME)
        collection = db.get_collection(MONGO_COLLECTION_NAME)
        mongo_status_message = "Connected"
        logger.info("Connected to MongoDB database '%s'.", MONGO_DB_NAME)
    except PyMongoError as exc:
        collection = None
        mongo_status_message = f"Connection failed: {exc}"
        logger.warning("MongoDB unavailable at startup: %s", exc)
else:
    logger.warning("MONGO_URI is not set. Predictions will run without database persistence.")

# ---------------- Model & Cascade Setup ---------------- #
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(BASE_DIR, "lung_detection_1.keras"))
if not os.path.isabs(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, MODEL_PATH)

model = load_model(MODEL_PATH)
logger.info("Model loaded successfully from: %s", MODEL_PATH)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# ---------------- Helper Functions ---------------- #

def _get_session_bucket(sid: str) -> dict:
    with _session_lock:
        if sid not in _session_store:
            if len(_session_store) >= MAX_TRACKED_SESSIONS:
                _session_store.popitem(last=False)
            _session_store[sid] = {
                "owned_files": deque(maxlen=MAX_FILES_PER_SESSION),
                "local_history": deque(maxlen=MAX_HISTORY_PER_SESSION),
            }
        else:
            _session_store.move_to_end(sid)
        return _session_store[sid]


def get_or_create_session_id() -> str:
    """Keep only the opaque session identifier inside the signed cookie."""
    sid = session.get("sid")
    if not sid or not isinstance(sid, str):
        sid = uuid.uuid4().hex
        session.clear()
        session["sid"] = sid
        session.modified = True
    _get_session_bucket(sid)
    return sid


def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def cleanup_file(path: str) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError as exc:
            logger.warning("Failed to remove temporary file %s: %s", path, exc)


def validate_image_file(image_path: str) -> tuple[bool, str]:
    """Verify the uploaded file is a readable, supported, non-corrupted image."""
    try:
        with Image.open(image_path) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_PIL_FORMATS:
                return False, "Unsupported image content format. Please upload PNG, JPG, JPEG, BMP, or WEBP."
            width, height = img.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                return False, f"Image resolution is too small ({width}x{height}). Minimum size is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px."
            img.verify()
        return True, ""
    except Image.DecompressionBombError:
        return False, "Image dimensions exceed safe processing limits."
    except (UnidentifiedImageError, OSError, ValueError):
        return False, "Uploaded file is corrupted or not a valid image."


def contains_face(image_path: str) -> bool:
    """Detect if a face exists in the uploaded image."""
    if face_cascade.empty():
        logger.warning("Haar cascade failed to load; skipping face detection.")
        return False
    image = cv2.imread(image_path)
    if image is None:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return len(faces) > 0


def validate_chest_xray(image_path: str) -> tuple[bool, str]:
    """
    Heuristic pre-screening to reject obvious non-X-ray inputs such as color photos,
    blank/flat tiles, uncorrelated noise, and extreme aspect ratios or exposures.
    Note: Heuristic validation cannot guarantee a clinical chest radiograph in all cases.
    """
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return False, "Unable to decode uploaded image."

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if height == 0 or width == 0:
        return False, "Uploaded image has invalid dimensions."

    aspect_ratio = width / height
    if aspect_ratio < 0.8 or aspect_ratio > 1.2:
        return False, "Uploaded image does not match expected frontal chest X-ray aspect ratio (0.8–1.2)."

    avg_intensity = float(np.mean(gray))
    if avg_intensity < 40 or avg_intensity > 200:
        return False, "Uploaded image brightness is outside typical chest X-ray exposure bounds."

    # Color check: ordinary RGB photographs and colorful screenshots have strong chroma
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    sat_fraction = float(np.mean(hsv[:, :, 1] > 50))
    b_ch, g_ch, r_ch = cv2.split(bgr)
    max_ch = np.maximum(np.maximum(b_ch, g_ch), r_ch).astype(np.int16)
    min_ch = np.minimum(np.minimum(b_ch, g_ch), r_ch).astype(np.int16)
    mean_channel_diff = float(np.mean(max_ch - min_ch))

    if (
        mean_sat > MAX_MEAN_SATURATION
        or sat_fraction > MAX_SATURATED_PIXEL_FRACTION
        or mean_channel_diff > MAX_MEAN_CHANNEL_DIFF
    ):
        return False, "Uploaded image appears to contain color photography or graphics rather than a grayscale chest X-ray."

    # Contrast check: reject solid/flat synthetic images
    std_raw = float(np.std(gray))
    if std_raw < MIN_GRAYSCALE_STD:
        return False, "Uploaded image lacks anatomical contrast expected in a chest X-ray."

    # Structure vs uncorrelated noise check: pure random noise collapses under mild blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    smooth_ratio = float(np.std(blurred)) / std_raw
    if smooth_ratio < MIN_STRUCTURE_SMOOTH_RATIO:
        return False, "Uploaded image resembles synthetic noise rather than structured chest radiograph anatomy."

    return True, ""


def is_chest_xray(image_path: str) -> bool:
    """Boolean wrapper around heuristic chest X-ray validation."""
    ok, _ = validate_chest_xray(image_path)
    return ok


def build_uncertainty_info(pneumonia_probability: float, confidence: float) -> dict:
    """Provide interpretive uncertainty guidance around the 50% decision threshold."""
    distance_from_threshold = abs(pneumonia_probability - 50.0)
    if distance_from_threshold < 15.0:
        return {
            "uncertainty_level": "high",
            "uncertainty_label": "Borderline / High Uncertainty",
            "uncertainty_message": (
                "The model score is close to the 50% decision boundary. Radiograph artifacts, "
                "exposure differences, or atypical presentation can shift borderline scores—clinical "
                "review by a qualified radiologist is strongly recommended."
            ),
        }
    if confidence < 85.0:
        return {
            "uncertainty_level": "moderate",
            "uncertainty_label": "Moderate Model Confidence",
            "uncertainty_message": (
                "The score shows a moderate lean toward this class, but deep-learning outputs are "
                "uncalibrated screening signals and must be correlated with clinical findings."
            ),
        }
    return {
        "uncertainty_level": "low",
        "uncertainty_label": "High Model Confidence",
        "uncertainty_message": (
            "The model score is well separated from the 50% threshold. Confirm all screening "
            "results with standard medical imaging review and clinical evaluation."
        ),
    }


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "File is too large. Maximum allowed size is 16 MB."}), 413


# ---------------- Routes ---------------- #

@app.route("/")
def index():
    get_or_create_session_id()
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        app.static_folder,
        "favicon.svg",
        mimetype="image/svg+xml",
    )


@app.route("/health", methods=["GET"])
def health():
    db_connected = False
    db_detail = mongo_status_message
    if mongo_client is not None:
        try:
            mongo_client.admin.command("ping")
            db_connected = collection is not None
            db_detail = "Connected" if db_connected else mongo_status_message
        except PyMongoError as exc:
            db_connected = False
            db_detail = f"Unavailable: {exc}"

    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "database_configured": bool(MONGO_URI),
        "database_connected": db_connected,
        "database_detail": db_detail,
    })


@app.route("/history", methods=["GET"])
def history():
    sid = session.get("sid")
    if not sid:
        resp = jsonify({"items": [], "database_connected": collection is not None, "session_scoped": True})
        resp.headers["Cache-Control"] = "no-store, private"
        return resp

    if collection is not None:
        try:
            cursor = (
                collection.find(
                    {"session_id": sid},
                    {
                        "_id": 0,
                        "result": 1,
                        "predicted_label": 1,
                        "confidence": 1,
                        "pneumonia_probability": 1,
                        "filename": 1,
                        "source": 1,
                        "created_at": 1,
                    },
                )
                .sort("_id", -1)
                .limit(MAX_HISTORY_PER_SESSION)
            )
            items = []
            for doc in cursor:
                created = doc.get("created_at")
                items.append({
                    "result": doc.get("result", ""),
                    "predicted_label": doc.get("predicted_label", ""),
                    "confidence": doc.get("confidence"),
                    "pneumonia_probability": doc.get("pneumonia_probability"),
                    "filename": doc.get("filename", ""),
                    "source": doc.get("source", "upload"),
                    "created_at": created.isoformat() if isinstance(created, datetime) else None,
                })
            resp = jsonify({"items": items, "database_connected": True, "session_scoped": True})
            resp.headers["Cache-Control"] = "no-store, private"
            return resp
        except PyMongoError as exc:
            logger.warning("Failed to fetch session history from MongoDB: %s", exc)

    bucket = _get_session_bucket(sid)
    with _session_lock:
        local_items = list(bucket["local_history"])
    resp = jsonify({"items": local_items, "database_connected": False, "session_scoped": True})
    resp.headers["Cache-Control"] = "no-store, private"
    return resp


@app.route("/predict", methods=["POST"])
def predict():
    file_path = ""
    try:
        sid = get_or_create_session_id()

        if "file" not in request.files:
            return jsonify({"error": "No file uploaded."}), 400

        file = request.files["file"]
        if not file or file.filename == "":
            return jsonify({"error": "No file selected."}), 400

        original_name = secure_filename(file.filename)
        if not original_name or not is_allowed_file(original_name):
            return jsonify({
                "error": "Unsupported file type. Please upload a PNG, JPG, JPEG, BMP, or WEBP chest X-ray image."
            }), 400

        source_type = "sample" if request.form.get("source") == "sample" else "upload"
        stored_name = f"{sid[:8]}_{uuid.uuid4().hex[:12]}_{original_name}"
        file_path = os.path.join(UPLOAD_FOLDER, stored_name)
        file.save(file_path)

        valid_img, validation_err = validate_image_file(file_path)
        if not valid_img:
            cleanup_file(file_path)
            return jsonify({"error": validation_err}), 400

        # Face check (original logic preserved)
        if contains_face(file_path):
            cleanup_file(file_path)
            return jsonify({
                "error": "Invalid image — a face was detected. Please upload a proper chest X-ray."
            }), 400

        # Enhanced X-ray validation (aspect ratio, brightness, color, contrast, noise)
        valid_xray, xray_err = validate_chest_xray(file_path)
        if not valid_xray:
            cleanup_file(file_path)
            return jsonify({"error": xray_err}), 400

        # Image preprocessing (original logic preserved)
        with Image.open(file_path) as raw_img:
            img = raw_img.resize((512, 512)).convert("RGB")
            img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Prediction (original logic preserved)
        prediction = model.predict(img_array, verbose=0)
        pneumonia_probability = float(prediction[0][0]) * 100
        normal_probability = 100.0 - pneumonia_probability

        if pneumonia_probability >= 50:
            predicted_label = "Pneumonia Detected"
            confidence = pneumonia_probability
            result_text = f"Pneumonia Detected ({pneumonia_probability:.2f}%)"
        else:
            predicted_label = "No Pneumonia Detected"
            confidence = normal_probability
            result_text = f"No Pneumonia Detected ({normal_probability:.2f}%)"

        uncertainty = build_uncertainty_info(pneumonia_probability, confidence)
        now_utc = datetime.now(timezone.utc)

        # Track file ownership and fallback history strictly server-side
        bucket = _get_session_bucket(sid)
        local_entry = {
            "result": result_text,
            "predicted_label": predicted_label,
            "confidence": round(confidence, 2),
            "pneumonia_probability": round(pneumonia_probability, 2),
            "filename": original_name,
            "source": source_type,
            "created_at": now_utc.isoformat(),
        }
        with _session_lock:
            bucket["owned_files"].append(stored_name)
            bucket["local_history"].appendleft(local_entry)

        # Save to MongoDB scoped to current session_id
        db_saved = False
        if collection is not None:
            try:
                record = {
                    "session_id": sid,
                    "result": result_text,
                    "predicted_label": predicted_label,
                    "confidence": round(confidence, 2),
                    "pneumonia_probability": round(pneumonia_probability, 2),
                    "filename": original_name,
                    "stored_filename": stored_name,
                    "source": source_type,
                    "created_at": now_utc,
                }
                collection.insert_one(record)
                db_saved = True
            except PyMongoError as exc:
                logger.warning("Failed to save prediction to MongoDB: %s", exc)

        return jsonify({
            "result": result_text,
            "predicted_label": predicted_label,
            "confidence": round(confidence, 2),
            "pneumonia_probability": round(pneumonia_probability, 2),
            "normal_probability": round(normal_probability, 2),
            "uncertainty_level": uncertainty["uncertainty_level"],
            "uncertainty_label": uncertainty["uncertainty_label"],
            "uncertainty_message": uncertainty["uncertainty_message"],
            "image_url": f"/uploads/{stored_name}",
            "filename": original_name,
            "source": source_type,
            "created_at": now_utc.isoformat(),
            "db_saved": db_saved,
        })

    except Exception as exc:
        cleanup_file(file_path)
        logger.exception("Error during prediction: %s", exc)
        return jsonify({"error": "An internal error occurred during prediction."}), 500


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    sid = session.get("sid")
    if not sid:
        return jsonify({"error": "Unauthorized access to uploaded radiograph."}), 403

    safe_name = secure_filename(filename)
    if not safe_name or safe_name != filename:
        return jsonify({"error": "Invalid filename."}), 400

    bucket = _get_session_bucket(sid)
    with _session_lock:
        owned_in_memory = safe_name in bucket["owned_files"]

    owned_in_db = False
    if not owned_in_memory and collection is not None:
        try:
            owned_in_db = collection.find_one(
                {"stored_filename": safe_name, "session_id": sid},
                {"_id": 1},
            ) is not None
        except PyMongoError:
            owned_in_db = False

    if not (owned_in_memory or owned_in_db):
        return jsonify({"error": "Access denied. You can only view radiographs from your own session."}), 403

    response = send_from_directory(UPLOAD_FOLDER, safe_name)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
    return response


# ---------------- Main ---------------- #
if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
