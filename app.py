"""Cat vs Dog classification service (Flask + TensorFlow/Keras).

Endpoints
  GET  /          -> simple status message
  GET  /health    -> {"status": "ok"}
  POST /predict   -> classify an image. Send EITHER:
                       * multipart/form-data with a file field named "file"
                       * JSON: {"image": "<base64 string or data URL>"}
"""
import base64
import binascii
import io
import os
import threading

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

# ---------------------------------------------------------------- config ----
MODEL_PATH = os.environ.get("MODEL_PATH", "cats_dogs.keras")
IMG_SIZE = (256, 256)                 # MUST match the size used in training
MAX_UPLOAD_BYTES = 5 * 1024 * 1024    # 5 MB request limit
MAX_PIXELS = 25_000_000               # reject huge images (decompression bombs)
MIN_SIDE = 32                         # reject tiny/degenerate images
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
LABELS = {0: "cat", 1: "dog"}         # Keras sorts classes alphabetically

Image.MAX_IMAGE_PIXELS = MAX_PIXELS   # Pillow raises an error past 2x this

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
CORS(app)  # lets a client hosted on another domain call this API

# Load the model ONCE at startup, not on every request.
import tensorflow as tf  # noqa: E402  (imported after config on purpose)

model = tf.keras.models.load_model(MODEL_PATH)
predict_lock = threading.Lock()


class BadInput(Exception):
    """Raised for any problem caused by the client's input (HTTP 400)."""


# ------------------------------------------------------------- helpers ------
def get_image_bytes():
    """Pull raw image bytes out of the request (file upload or base64 JSON)."""
    if "file" in request.files:
        f = request.files["file"]
        if not f or f.filename == "":
            raise BadInput("Empty file or filename.")
        data = f.read()
    elif request.is_json:
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("image"), str):
            raise BadInput('JSON body must look like {"image": "<base64>"}.')
        b64 = body["image"].strip()
        if b64.startswith("data:"):               # strip "data:image/png;base64,"
            if "," not in b64:
                raise BadInput("Malformed data URL.")
            b64 = b64.split(",", 1)[1]
        try:
            data = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError):
            raise BadInput("Image is not valid base64.")
    else:
        raise BadInput(
            'No image found. Send a form file named "file" or JSON {"image": base64}.'
        )

    if not data:
        raise BadInput("Uploaded image is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise BadInput("Image is too large (max 5 MB).")
    return data


def load_and_preprocess(data):
    """Validate the bytes really are an image, then make a model-ready array."""
    # Pass 1: verify() checks file integrity but invalidates the object.
    try:
        Image.open(io.BytesIO(data)).verify()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise BadInput("File is not a valid or readable image.")

    # Pass 2: reopen for real use.
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMATS:
            raise BadInput(
                f"Unsupported image type. Allowed: {', '.join(sorted(ALLOWED_FORMATS))}."
            )
        width, height = img.size  # read from the header, no full decode yet
        if width < MIN_SIDE or height < MIN_SIDE:
            raise BadInput(f"Image is too small (min {MIN_SIDE}x{MIN_SIDE}).")
        if width * height > MAX_PIXELS:
            raise BadInput("Image dimensions are too large.")
        img = img.convert("RGB")          # handles PNG alpha, grayscale, palette
        img = img.resize(IMG_SIZE)        # any input size -> 256x256
    except BadInput:
        raise
    except (OSError, ValueError, Image.DecompressionBombError):
        raise BadInput("Image could not be processed.")

    arr = np.asarray(img, dtype="float32") / 255.0   # same scaling as training
    return arr[np.newaxis, ...]                      # shape (1, 256, 256, 3)


# -------------------------------------------------------------- routes ------
@app.get("/")
def index():
    return jsonify(service="cat-vs-dog classifier", usage="POST an image to /predict")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    try:
        x = load_and_preprocess(get_image_bytes())
    except BadInput as e:
        return jsonify(error=str(e)), 400

    try:
        with predict_lock:
            score = float(model.predict(x, verbose=0)[0][0])  # sigmoid output
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction failed on the server."), 500

    label = LABELS[1] if score > 0.5 else LABELS[0]
    confidence = score if score > 0.5 else 1.0 - score
    return jsonify(label=label, confidence=round(confidence, 4), raw_score=round(score, 4))


# ------------------------------------------------------ error handlers ------
@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Request too large (max 5 MB)."), 413


@app.errorhandler(404)
def not_found(_):
    return jsonify(error="Not found."), 404


@app.errorhandler(405)
def bad_method(_):
    return jsonify(error="Method not allowed."), 405


@app.errorhandler(500)
def server_error(_):
    return jsonify(error="Internal server error."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
