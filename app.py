import os
import base64
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io

# -------------------------------
# Flask app setup
# -------------------------------
app = Flask(__name__)

# Load fine-tuned model
MODEL_PATH = "waste_classifier_balanced_finetuned_v1.keras"
model = load_model(MODEL_PATH)

# IMPORTANT: match the folder order from training (alphabetical)
# Your dataset folders: hazardous, inorganic, organic
class_names = ["hazardous", "inorganic", "organic"]

# -------------------------------
# Routes
# -------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        img_data = data["image"]

        # Remove "data:image/png;base64," prefix
        img_data = img_data.split(",")[1]

        # Decode base64 string to bytes
        img_bytes = base64.b64decode(img_data)

        # Open image with PIL
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img = img.resize((128, 128))  # must match training size

        # Convert to numpy array
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # normalization

        # Predict
        preds = model.predict(img_array)
        class_index = np.argmax(preds[0])
        confidence = float(np.max(preds[0]))

        # Optional: mark uncertain if too low confidence
        if confidence < 0.6:
            return jsonify({
                "class": "uncertain",
                "confidence": f"{confidence:.2f}"
            })

        return jsonify({
            "class": class_names[class_index],
            "confidence": f"{confidence:.2f}"
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# -------------------------------
# Run app
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
