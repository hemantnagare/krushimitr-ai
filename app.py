import os
import json
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# -------------------------
# Load Model and Labels
# -------------------------
MODEL_PATH = "krushimitr_model.h5"
LABELS_PATH = "labels.json"

print("Loading model...")
model = load_model(MODEL_PATH)

with open(LABELS_PATH, "r") as f:
    labels = json.load(f)

# -------------------------
# Flask App
# -------------------------
app = Flask(__name__)

# Disease solutions mapping
disease_solutions = {
    "healthy": "Your crop is healthy. Maintain proper watering and nutrition.",
    "blight": "Use copper-based fungicides. Remove infected leaves immediately.",
    "leaf_rust": "Spray sulfur-based fungicide. Improve air circulation.",
    "late_blight": "Apply mancozeb or chlorothalonil fungicide. Avoid waterlogging."
}

# -------------------------
# Helper function
# -------------------------
def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    class_name = labels[str(class_idx)]
    solution = disease_solutions.get(class_name, "No solution found.")
    return {"prediction": class_name, "solution": solution}

# -------------------------
# Routes
# -------------------------
@app.route("/")
def home():
    return "🌱 KrushiMitr AI API is running. Use /predict (API) or /upload (browser form)."

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    filepath = "temp.jpg"
    file.save(filepath)
    result = predict_disease(filepath)
    os.remove(filepath)
    return jsonify(result)

@app.route("/upload", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        file = request.files["file"]
        if not file:
            return "No file uploaded", 400
        filepath = "temp.jpg"
        file.save(filepath)
        result = predict_disease(filepath)
        os.remove(filepath)
        return render_template_string('''
            <h2>🌱 KrushiMitr AI Result</h2>
            <p><b>Disease:</b> {{prediction}}</p>
            <p><b>Solution:</b> {{solution}}</p>
            <br><a href="/upload">Upload another image</a>
        ''', prediction=result["prediction"], solution=result["solution"])

    return render_template_string('''
        <h2>🌱 KrushiMitr AI - Upload Leaf Image</h2>
        <form method="POST" enctype="multipart/form-data">
            <input type="file" name="file" required>
            <input type="submit" value="Predict">
        </form>
    ''')

# -------------------------
# Run Server
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
