from flask import Flask, render_template, request, send_file
from PIL import Image
import numpy as np
import os
import torch
from quantum_model import QuantumDRClassifier
import matplotlib.pyplot as plt
from datetime import datetime

app = Flask(__name__)
UPLOAD_FOLDER = "colored_images"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load/initialize model
model = QuantumDRClassifier(num_qubits=4)
model.fit([[0.1, 0.2, 0.3, 0.4]], [0])  # Dummy fit for initialization

# Map class to risk level and percentage
RISK_MAP = {
    0: ("No_DR", 5),
    1: ("Mild", 25),
    2: ("Moderate", 50),
    3: ("Severe", 75),
    4: ("Proliferate_DR", 95)
}

def extract_features(img_path):
    img = Image.open(img_path).convert("L").resize((32, 32))
    arr = np.array(img).flatten()
    features = arr[:4] / 255.0  # Normalize and reduce
    return np.array([features])

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    risk_level = None
    percentage = None
    uploaded_image = None

    if request.method == "POST":
        file = request.files["image"]
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
            uploaded_image = file.filename

            features = extract_features(filepath)
            pred_class = model.predict(features)[0]

            risk_level, percentage = RISK_MAP.get(pred_class, ("Unknown", 0))
            prediction = f"{risk_level} (Risk: {percentage}%)"

            # Save report
            report_path = os.path.join("static", "report.txt")
            with open(report_path, "w") as f:
                f.write(f"Diabetic Retinopathy Report\n")
                f.write(f"Time: {datetime.now()}\n")
                f.write(f"Predicted Risk Level: {risk_level}\n")
                f.write(f"Risk Percentage: {percentage}%\n")
                f.write(f"Uploaded File: {file.filename}\n")

    return render_template("index.html",
                           prediction=prediction,
                           image_path=uploaded_image,
                           percentage=percentage)

@app.route("/report")
def report():
    return send_file("static/report.txt", as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)