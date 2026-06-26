from flask import Flask, render_template, request
import os
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)

# Folder to save uploaded images
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model
model = load_model("model.h5")

# ⚠️ IMPORTANT: CHANGE THIS ORDER BASED ON YOUR TRAINING
class_names = ['glass', 'metal', 'paper', 'plastic', 'organic', 'cardboard']


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]

        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            # 🔥 Image preprocessing (FIXED)
            img = Image.open(filepath).convert('RGB')
            img = img.resize((224, 224))
            img = np.array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            # Prediction
            pred = model.predict(img)
            confidence = np.max(pred) * 100
            label = class_names[np.argmax(pred)]

            # Debug (optional)
            print("Prediction:", pred)

            return render_template(
                "index.html",
                prediction=label,
                confidence=round(confidence, 2),
                img_path=filepath
            )

    return render_template("index.html", prediction=None)


if __name__ == "__main__":
    app.run(debug=True)