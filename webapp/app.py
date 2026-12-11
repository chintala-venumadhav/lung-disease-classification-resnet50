import os
import sys
import io
import json
import tempfile
import uuid

# Auto-detect project virtual environment if invoked from global Python
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENV_SITE = os.path.join(_PROJECT_ROOT, ".venv", "Lib", "site-packages")
if os.path.isdir(_VENV_SITE) and _VENV_SITE not in sys.path:
    sys.path.insert(0, _VENV_SITE)

import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, jsonify, make_response, redirect, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import config
from src.gradcam import generate_gradcam_artifacts
from src.preprocess import load_model_metadata, preprocess_for_model
from src.quality_check import check_image_quality
from webapp.assistant import answer_question
from webapp.database import (
    delete_prediction,
    get_prediction,
    get_prediction_stats,
    init_db,
    insert_prediction,
    list_predictions,
)
from webapp.pdf_report import build_prediction_pdf
from webapp.translations import SUPPORTED_LANGS, get_lang, get_translations


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "saved_models",
    "resnet50_best.h5"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "webapp",
    "static",
    "uploads"
)

GRADCAM_FOLDER = os.path.join(
    BASE_DIR,
    "webapp",
    "static",
    "gradcam"
)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral_Pneumonia"
]

IMG_SIZE = (224, 224)


# --------------------------------------------------
# FLASK APP
# --------------------------------------------------

app = Flask(__name__)

# Use writable upload folder locally, or system temp dir in read-only/serverless environments
try:
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(GRADCAM_FOLDER, exist_ok=True)
    app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
    app.config["GRADCAM_FOLDER"] = GRADCAM_FOLDER
except OSError:
    _TMP_UPLOADS = os.path.join(tempfile.gettempdir(), "uploads")
    _TMP_GRADCAM = os.path.join(tempfile.gettempdir(), "gradcam")
    os.makedirs(_TMP_UPLOADS, exist_ok=True)
    os.makedirs(_TMP_GRADCAM, exist_ok=True)
    app.config["UPLOAD_FOLDER"] = _TMP_UPLOADS
    app.config["GRADCAM_FOLDER"] = _TMP_GRADCAM

DB_PATH = os.path.join(BASE_DIR, "webapp", "predictions.db")
try:
    init_db(DB_PATH)
    app.config["DB_PATH"] = DB_PATH
except OSError:
    _TMP_DB = os.path.join(tempfile.gettempdir(), "predictions.db")
    init_db(_TMP_DB)
    app.config["DB_PATH"] = _TMP_DB


@app.context_processor
def inject_i18n():
    lang = get_lang(request)
    return {"lang": lang, "t": get_translations(lang)}


@app.route("/set-language/<lang>")
def set_language(lang):
    chosen = lang if lang in SUPPORTED_LANGS else "en"
    target = request.referrer or url_for("home")
    resp = make_response(redirect(target))
    resp.set_cookie("lang", chosen, max_age=60 * 60 * 24 * 30)
    return resp


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("Loading model from:")
print(MODEL_PATH)

model = None
model_meta = {
    "preprocess_mode": "rescale",
    "use_clahe": False,
    "img_size": list(IMG_SIZE),
}
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )
    model_meta = load_model_metadata(MODEL_PATH)
    print(f"Model loaded successfully! (preprocess={model_meta.get('preprocess_mode')}, clahe={model_meta.get('use_clahe')})")
else:
    print(f"WARNING: Model file not found at {MODEL_PATH}")


# --------------------------------------------------
# FILE CHECK
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_image(image_source, generate_gradcam=True, save_gradcam_to_disk=False):
    if model is None:
        raise RuntimeError(f"Trained model not found at {MODEL_PATH}")

    quality = check_image_quality(image_source)
    if not quality["is_valid"]:
        raise ValueError("; ".join(quality["errors"]))

    image_array, display_rgb = preprocess_for_model(
        image_source,
        preprocess_mode=model_meta.get("preprocess_mode", "rescale"),
        use_clahe=bool(model_meta.get("use_clahe", False)),
        size=tuple(model_meta.get("img_size", IMG_SIZE)),
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        predictions[predicted_index] * 100
    )

    probabilities = {
        CLASS_NAMES[i]: round(float(predictions[i] * 100), 2)
        for i in range(len(CLASS_NAMES))
    }
    sorted_probabilities = dict(
        sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    )

    gradcam_filename = None
    gradcam_data_uri = None
    if generate_gradcam:
        try:
            out_dir = app.config["GRADCAM_FOLDER"] if save_gradcam_to_disk else None
            _, gradcam_filename, gradcam_data_uri = generate_gradcam_artifacts(
                model,
                image_array,
                display_rgb,
                class_index=predicted_index,
                output_dir=out_dir,
            )
        except Exception as exc:
            print(f"Grad-CAM generation skipped: {exc}")

    return (
        predicted_class,
        confidence,
        sorted_probabilities,
        quality,
        gradcam_filename,
        gradcam_data_uri,
    )


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.route("/")
def home():

    return render_template(
        "index.html",
        active_tab="home",
    )


# --------------------------------------------------
# PREDICT
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return render_template(
            "index.html",
            error="Please select an image."
        )

    file = request.files["image"]

    if file.filename == "":

        return render_template(
            "index.html",
            error="Please select an image."
        )

    if not allowed_file(file.filename):

        return render_template(
            "index.html",
            error="Only PNG, JPG and JPEG images are allowed."
        )

    safe_name = secure_filename(file.filename)
    filename = f"{uuid.uuid4().hex[:8]}_{safe_name}"

    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    file.save(image_path)

    try:

        predicted_class, confidence, probabilities, quality, gradcam_filename, gradcam_data_uri = predict_image(
            image_path,
            generate_gradcam=True,
            save_gradcam_to_disk=True,
        )

        prediction_id = insert_prediction(
            db_path=app.config["DB_PATH"],
            original_filename=safe_name,
            stored_filename=filename,
            gradcam_filename=gradcam_filename,
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=probabilities,
            quality_status=quality["status"],
            quality_score=quality["quality_score"],
            quality_warnings=quality["warnings"],
            model_name=os.path.basename(MODEL_PATH),
        )

        return render_template(
            "index.html",
            active_tab="home",
            prediction_id=prediction_id,
            prediction=predicted_class,
            confidence=f"{confidence:.2f}",
            probabilities=probabilities,
            quality=quality,
            image_filename=filename,
            gradcam_filename=gradcam_filename,
            gradcam_data_uri=gradcam_data_uri,
        )

    except ValueError as e:
        return render_template(
            "index.html",
            error=str(e)
        )

    except Exception as e:

        print("Prediction error:")
        print(e)

        return render_template(
            "index.html",
            error=f"Prediction failed: {str(e)}"
        )


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
    })


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def api_predict():
    if request.method == "OPTIONS":
        return ("", 204)

    if "image" not in request.files:
        return jsonify({"error": "Please select an image."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Please select an image."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Only PNG, JPG and JPEG images are allowed."}), 400

    try:
        image_bytes = file.read()
        safe_name = secure_filename(file.filename) or "upload.png"
        stored_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
        stored_path = os.path.join(app.config["UPLOAD_FOLDER"], stored_name)
        with open(stored_path, "wb") as f:
            f.write(image_bytes)

        predicted_class, confidence, probabilities, quality, gradcam_filename, gradcam_data_uri = predict_image(
            stored_path,
            generate_gradcam=True,
            save_gradcam_to_disk=True,
        )

        prediction_id = insert_prediction(
            db_path=app.config["DB_PATH"],
            original_filename=safe_name,
            stored_filename=stored_name,
            gradcam_filename=gradcam_filename,
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=probabilities,
            quality_status=quality["status"],
            quality_score=quality["quality_score"],
            quality_warnings=quality["warnings"],
            model_name=os.path.basename(MODEL_PATH),
        )

        return jsonify({
            "prediction_id": prediction_id,
            "prediction": predicted_class,
            "confidence": round(confidence, 2),
            "probabilities": probabilities,
            "quality": quality,
            "gradcam_image": gradcam_data_uri,
            "pdf_report_url": url_for("download_pdf_report", pred_id=prediction_id),
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# --------------------------------------------------
# HISTORY & PDF REPORTS (PHASE 3)
# --------------------------------------------------

@app.route("/history")
def history():
    class_filter = request.args.get("class_filter", "ALL")
    search_query = request.args.get("q", "").strip()
    records = list_predictions(
        app.config["DB_PATH"],
        class_filter=class_filter,
        search=search_query,
        limit=100,
    )
    return render_template(
        "history.html",
        active_tab="history",
        records=records,
        class_names=CLASS_NAMES,
        class_filter=class_filter,
        search_query=search_query,
    )


@app.route("/history/<int:pred_id>/delete", methods=["POST"])
def delete_history_item(pred_id):
    delete_prediction(app.config["DB_PATH"], pred_id)
    return redirect(url_for("history"))


@app.route("/api/history", methods=["GET"])
def api_history():
    class_filter = request.args.get("class_filter", "ALL")
    search_query = request.args.get("q", "").strip()
    limit = min(int(request.args.get("limit", 50)), 200)
    records = list_predictions(
        app.config["DB_PATH"],
        class_filter=class_filter,
        search=search_query,
        limit=limit,
    )
    return jsonify({"records": records, "count": len(records)})


@app.route("/api/history/<int:pred_id>", methods=["GET", "DELETE"])
def api_history_item(pred_id):
    if request.method == "DELETE":
        deleted = delete_prediction(app.config["DB_PATH"], pred_id)
        if not deleted:
            return jsonify({"error": "Prediction not found"}), 404
        return jsonify({"deleted": True, "id": pred_id})

    record = get_prediction(app.config["DB_PATH"], pred_id)
    if record is None:
        return jsonify({"error": "Prediction not found"}), 404
    return jsonify(record)


@app.route("/report/<int:pred_id>/pdf")
def download_pdf_report(pred_id):
    record = get_prediction(app.config["DB_PATH"], pred_id)
    if record is None:
        return jsonify({"error": "Prediction report not found"}), 404

    upload_path = (
        os.path.join(app.config["UPLOAD_FOLDER"], record["stored_filename"])
        if record.get("stored_filename")
        else None
    )
    gradcam_path = (
        os.path.join(app.config["GRADCAM_FOLDER"], record["gradcam_filename"])
        if record.get("gradcam_filename")
        else None
    )

    pdf_bytes = build_prediction_pdf(record, upload_path=upload_path, gradcam_path=gradcam_path)
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"chest_xray_report_{pred_id}.pdf",
    )


# --------------------------------------------------
# AI DISEASE ASSISTANT (PHASE 4)
# --------------------------------------------------

def _save_and_predict_upload(file_storage):
    """Validate, save upload, run model + Grad-CAM, and record in SQLite."""
    if not file_storage or file_storage.filename == "":
        raise ValueError("Please select an image.")
    if not allowed_file(file_storage.filename):
        raise ValueError("Only PNG, JPG and JPEG images are allowed.")

    safe_name = secure_filename(file_storage.filename) or "upload.png"
    stored_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    stored_path = os.path.join(app.config["UPLOAD_FOLDER"], stored_name)
    file_storage.save(stored_path)

    predicted_class, confidence, probabilities, quality, gradcam_filename, gradcam_data_uri = predict_image(
        stored_path,
        generate_gradcam=True,
        save_gradcam_to_disk=True,
    )

    prediction_id = insert_prediction(
        db_path=app.config["DB_PATH"],
        original_filename=safe_name,
        stored_filename=stored_name,
        gradcam_filename=gradcam_filename,
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        quality_status=quality["status"],
        quality_score=quality["quality_score"],
        quality_warnings=quality["warnings"],
        model_name=os.path.basename(MODEL_PATH),
    )

    return {
        "prediction_id": prediction_id,
        "original_filename": safe_name,
        "stored_filename": stored_name,
        "gradcam_filename": gradcam_filename,
        "gradcam_data_uri": gradcam_data_uri,
        "predicted_class": predicted_class,
        "confidence": round(confidence, 2),
        "probabilities": probabilities,
        "quality": quality,
        "quality_status": quality["status"],
        "quality_score": quality["quality_score"],
    }


def _build_comparison_rows(scan_a, scan_b):
    probs_a = scan_a.get("probabilities", {})
    probs_b = scan_b.get("probabilities", {})
    rows = []
    for cls_name in CLASS_NAMES:
        pa = float(probs_a.get(cls_name, 0.0))
        pb = float(probs_b.get(cls_name, 0.0))
        rows.append({
            "class_name": cls_name,
            "prob_a": round(pa, 2),
            "prob_b": round(pb, 2),
            "delta": round(pb - pa, 2),
        })
    return rows


def _load_verified_eval_metrics():
    reports_dir = os.path.join(BASE_DIR, "outputs", "reports")
    for fname in ("resnet50_improved_metrics.json", "resnet50_best_metrics.json"):
        fpath = os.path.join(reports_dir, fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


@app.route("/api/assistant", methods=["POST", "OPTIONS"])
def api_assistant():
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(silent=True) or {}
    question = payload.get("question", "")
    lang = payload.get("lang") or get_lang(request)
    current_prediction = payload.get("current_prediction")
    return jsonify(answer_question(question, lang=lang, current_prediction=current_prediction))


# --------------------------------------------------
# COMPARE & ADMIN DASHBOARD (PHASE 5)
# --------------------------------------------------

@app.route("/compare", methods=["GET", "POST"])
def compare():
    history_records = list_predictions(app.config["DB_PATH"], limit=100)
    scan_a = None
    scan_b = None
    scan_a_id = None
    scan_b_id = None
    error = None

    if request.method == "POST":
        try:
            scan_a = _save_and_predict_upload(request.files.get("image_a"))
            scan_b = _save_and_predict_upload(request.files.get("image_b"))
            history_records = list_predictions(app.config["DB_PATH"], limit=100)
        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            error = f"Comparison failed: {exc}"
    else:
        raw_a = request.args.get("scan_a")
        raw_b = request.args.get("scan_b")
        if raw_a and raw_b:
            try:
                scan_a_id = int(raw_a)
                scan_b_id = int(raw_b)
                scan_a = get_prediction(app.config["DB_PATH"], scan_a_id)
                scan_b = get_prediction(app.config["DB_PATH"], scan_b_id)
                if not scan_a or not scan_b:
                    error = "One or both selected scans were not found."
            except ValueError:
                error = "Invalid scan IDs selected."

    comparison_rows = _build_comparison_rows(scan_a, scan_b) if (scan_a and scan_b) else []
    return render_template(
        "compare.html",
        active_tab="compare",
        history_records=history_records,
        scan_a=scan_a,
        scan_b=scan_b,
        scan_a_id=scan_a_id,
        scan_b_id=scan_b_id,
        comparison_rows=comparison_rows,
        error=error,
    )


@app.route("/api/compare", methods=["POST", "OPTIONS"])
def api_compare():
    if request.method == "OPTIONS":
        return ("", 204)
    try:
        scan_a = _save_and_predict_upload(request.files.get("image_a"))
        scan_b = _save_and_predict_upload(request.files.get("image_b"))
        return jsonify({
            "scan_a": scan_a,
            "scan_b": scan_b,
            "comparison": _build_comparison_rows(scan_a, scan_b),
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Comparison failed: {exc}"}), 500


@app.route("/admin")
def admin_dashboard():
    stats = get_prediction_stats(app.config["DB_PATH"])
    eval_metrics = _load_verified_eval_metrics()
    return render_template(
        "admin.html",
        active_tab="admin",
        stats=stats,
        eval_metrics=eval_metrics,
    )


@app.route("/api/admin/stats", methods=["GET"])
def api_admin_stats():
    stats = get_prediction_stats(app.config["DB_PATH"])
    eval_metrics = _load_verified_eval_metrics()
    return jsonify({
        "prediction_stats": stats,
        "model_evaluation": eval_metrics,
    })


# --------------------------------------------------
# RUN
# --------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    debug = not bool(os.environ.get("PORT"))

    app.run(
        debug=debug,
        host=host,
        port=port
    )