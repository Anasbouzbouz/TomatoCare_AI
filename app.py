"""Démonstration Flask du modèle MobileNetV2 déjà entraîné."""
import argparse
import base64
from hashlib import file_digest
from io import BytesIO
import json
import os
from pathlib import Path
import warnings

import numpy as np
from flask import Flask, Request, abort, make_response, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge, UnsupportedMediaType

from gradcam import generate_gradcam

ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (224, 224)
MAX_PIXELS = int(os.environ.get("TOMATOCARE_MAX_IMAGE_PIXELS", 20_000_000))


class MemoryUploadRequest(Request):
    """Garde les photos envoyées en mémoire, sous la limite Flask."""

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return BytesIO()


def read_json(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class_names = read_json("class_names.json")
profiles = read_json("diseases.json")
settings = read_json("model_info.json")
model_path = ROOT / "models/tomato_mobilenetv2.keras"
if (sha256(model_path) != settings["model_sha256"]
        or sha256(ROOT / "data/class_names.json") != settings["class_names_sha256"]
        or len(class_names) != 11 or set(class_names) != set(profiles)):
    raise ValueError("Model, class order or disease profiles could not be verified.")
model = tf.keras.models.load_model(model_path, compile=False)
if tuple(model.input_shape[1:]) != (*IMAGE_SIZE, 3) or model.output_shape[-1] != len(class_names):
    raise ValueError("Unexpected model input or output shape.")

rejection_mode = os.environ.get("TOMATOCARE_REJECTION", "default")
if rejection_mode == "default":
    rejection_mode = "normalized_entropy"
thresholds = settings["ood_thresholds"]
if rejection_mode not in {"off", *thresholds} or MAX_PIXELS <= 0:
    raise ValueError("Invalid rejection mode or pixel limit.")
rule = None if rejection_mode == "off" else {"calibration_status": "experimental_unvalidated"}

app = Flask(__name__, static_folder=None)
app.request_class = MemoryUploadRequest
app.config.update(DEBUG=False, MAX_CONTENT_LENGTH=10 * 1024 * 1024, MAX_FORM_PARTS=8)


def decode_image(payload):
    """Vérifie le format réel puis applique l’orientation de la photo."""
    if not payload:
        raise BadRequest("Choose a JPEG or PNG image to analyze.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(payload)) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise RequestEntityTooLarge("This image has too many pixels.")
                if image.format not in {"JPEG", "PNG"}:
                    raise UnsupportedMediaType("Use a JPEG or PNG image.")
                return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise RequestEntityTooLarge("This image has too many pixels.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise BadRequest("This image could not be decoded. Try another JPEG or PNG.") from exc


def preprocess_image(image):
    padded = tf.image.resize_with_pad(tf.convert_to_tensor(np.asarray(image)), *IMAGE_SIZE)
    return tf.expand_dims(preprocess_input(padded), axis=0)


def ood_score(scores, method):
    """Renvoie un score d’acceptation, élevé pour une prédiction concentrée."""
    values = np.asarray(scores, dtype=np.float64)
    if (values.shape != (len(class_names),) or not np.isfinite(values).all()
            or (values < 0).any() or not np.isclose(values.sum(), 1, atol=1e-5)):
        raise ValueError("Expected a finite probability vector.")
    if method == "normalized_entropy":
        positive = values[values > 0]
        entropy = -np.sum(positive * np.log(positive)) / np.log(values.size)
        return float(np.clip(1 - entropy, 0, 1))
    return float(np.clip(values.max(), 0, 1))


def classify(batch, method=None):
    """Calcule les probabilités, le Top-3 et la décision de rejet."""
    method = rejection_mode if method is None else method
    scores = np.asarray(model(batch, training=False))[0]
    score = ood_score(scores, method)
    top = [
        {"index": int(i), "label": class_names[i], "confidence": float(scores[i])}
        for i in np.argsort(-scores, kind="stable")[:3]
    ]
    return {"probabilities": scores, "best": top[0], "top": top,
            "rejected": method != "off" and score < thresholds[method]}


def jpeg_data_url(image, *, max_side=None):
    if max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def page(status=200, **context):
    response = make_response(render_template(
        "index.html", model_info=settings, num_classes=len(class_names), rule=rule, **context
    ), status)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def home():
    return page()


@app.get("/static/<path:filename>")
def static(filename):
    if filename not in {"style.css", "upload.js"}:
        abort(404)
    return send_from_directory(ROOT / "static", filename)


@app.errorhandler(413)
def request_too_large(error):
    return page(413, error="The request is too large. Choose a smaller JPEG or PNG.")


@app.post("/predict")
def predict():
    try:
        uploads = [item for item in request.files.getlist("image") if item.filename]
        if len(uploads) != 1:
            return page(400, error="Choose one JPEG or PNG image to analyze.")
        payload = uploads[0].read()
        try:
            image = decode_image(payload)
        except HTTPException as exc:
            return page(exc.code, error=exc.description)
        batch = preprocess_image(image)
        result = classify(batch)
    except RequestEntityTooLarge:
        raise
    except Exception:
        app.logger.exception("Classification failed.")
        return page(500, error="The image could not be analyzed right now. Try again.")

    if result["rejected"]:
        return page(result=result)

    best = result["best"]
    explanation_url = None
    try:
        overlay = generate_gradcam(model, batch, best["index"])
        if overlay is not None:
            explanation_url = jpeg_data_url(Image.fromarray(overlay))
    except Exception:
        app.logger.exception("Grad-CAM failed.")

    return page(result=result, profiles=profiles, profile=profiles[best["label"]],
                original_url=jpeg_data_url(image, max_side=1024), explanation_url=explanation_url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the TomatoCare AI demonstration.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    options = parser.parse_args()
    app.run(host=options.host, port=options.port, debug=False, use_reloader=False)
