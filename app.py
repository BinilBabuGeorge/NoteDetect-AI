# ================================================
#   Indian Currency Detector - Flask Backend
# ================================================

from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import pickle
import base64
import tensorflow as tf
from io import BytesIO
from PIL import Image
import os

app = Flask(__name__)

IMG_SIZE = 128

# ---- Load model and label encoder ----
print("Loading model...")
model = tf.keras.models.load_model("currency_model.h5")
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)
print(f"Model loaded | Classes: {le.classes_}")

DENOMINATION_INFO = {
    "10":   {"color": "#FF6B35", "symbol": "₹10",  "desc": "Ten Rupees"},
    "20":   {"color": "#00C853", "symbol": "₹20",  "desc": "Twenty Rupees"},
    "50":   {"color": "#2979FF", "symbol": "₹50",  "desc": "Fifty Rupees"},
    "100":  {"color": "#D500F9", "symbol": "₹100", "desc": "One Hundred Rupees"},
    "200":  {"color": "#00BCD4", "symbol": "₹200", "desc": "Two Hundred Rupees"},
    "500":  {"color": "#FFD600", "symbol": "₹500", "desc": "Five Hundred Rupees"},
    "2000": {"color": "#E91E63", "symbol": "₹2000","desc": "Two Thousand Rupees"},
}

def preprocess_image(img_array):
    img = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict(img_array):
    processed = preprocess_image(img_array)
    predictions = model.predict(processed, verbose=0)
    confidence = float(np.max(predictions)) * 100
    pred_index = int(np.argmax(predictions))
    denomination = str(le.classes_[pred_index])
    info = DENOMINATION_INFO.get(denomination, {
        "color": "#00FF88",
        "symbol": f"₹{denomination}",
        "desc": f"{denomination} Rupees"
    })
    return {
        "denomination": denomination,
        "confidence": round(confidence, 2),
        "color": info["color"],
        "symbol": info["symbol"],
        "desc": info["desc"]
    }

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict_upload", methods=["POST"])
def predict_upload():
    try:
        file = request.files["image"]
        img = Image.open(file.stream).convert("RGB")
        img_array = np.array(img)
        result = predict(img_array)
        return jsonify({"success": True, **result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    try:
        data = request.json["image"]
        # decode base64 image from camera
        img_data = base64.b64decode(data.split(",")[1])
        img = Image.open(BytesIO(img_data)).convert("RGB")
        img_array = np.array(img)
        result = predict(img_array)
        return jsonify({"success": True, **result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
