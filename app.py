from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
from PIL import Image
import os

from agents.orchestrator import run_agent

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def preprocess(image_path):
    img = Image.open(image_path)
    img = img.resize((128, 128))
    img = np.array(img)

    if img.shape[-1] != 3:
        img = np.stack((img,) * 3, axis=-1)

    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    return img

@app.route("/predict-agent", methods=["POST"])
def predict_agent():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    image = preprocess(path)

    # 🧠 Agentic AI runs here
    result = run_agent(image)

    return jsonify(result)

@app.route("/")
def index():
    return render_template(
        "index.html"
    )


if __name__ == "__main__":
    app.run(debug=True)