import os
import sys
import io
import tempfile

# Auto-detect project virtual environment if invoked from global Python
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENV_SITE = os.path.join(_PROJECT_ROOT, ".venv", "Lib", "site-packages")
if os.path.isdir(_VENV_SITE) and _VENV_SITE not in sys.path:
    sys.path.insert(0, _VENV_SITE)

import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename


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
    app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
except OSError:
    _TMP_UPLOADS = os.path.join(tempfile.gettempdir(), "uploads")
    os.makedirs(_TMP_UPLOADS, exist_ok=True)
    app.config["UPLOAD_FOLDER"] = _TMP_UPLOADS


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
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )
    print("Model loaded successfully!")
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

def predict_image(image_source):
    if model is None:
        raise RuntimeError(f"Trained model not found at {MODEL_PATH}")

    if isinstance(image_source, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image_source)).convert("RGB")
    else:
        image = Image.open(image_source).convert("RGB")

    image = image.resize(IMG_SIZE)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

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
        CLASS_NAMES[i]: float(predictions[i] * 100)
        for i in range(len(CLASS_NAMES))
    }

    return (
        predicted_class,
        confidence,
        probabilities
    )


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.route("/")
def home():

    return render_template(
        "index.html"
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

    filename = secure_filename(file.filename)

    image_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    file.save(image_path)

    try:

        predicted_class, confidence, probabilities = predict_image(
            image_path
        )

        return render_template(
            "index.html",
            prediction=predicted_class,
            confidence=f"{confidence:.2f}",
            probabilities=probabilities,
            image_filename=filename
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
        predicted_class, confidence, probabilities = predict_image(image_bytes)
        return jsonify({
            "prediction": predicted_class,
            "confidence": round(confidence, 2),
            "probabilities": probabilities,
        })
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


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