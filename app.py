from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
import tensorflow as tf
import json
import uuid

from image_utils import prepare_image, get_leaf_observation

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.secret_key = "change-this-secret-key"
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

model = None
class_names = []

def load_model():
    """Load the trained model and class names when the app starts."""
    global model, class_names
    if MODEL_PATH.exists() and CLASS_PATH.exists():
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_PATH, "r", encoding="utf-8") as file:
            class_names = json.load(file)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

try:
    load_model()
except Exception as error:
    print("Model could not be loaded:", error)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    image_url = None
    observation = None

    if request.method == "POST":
        if "leaf_image" not in request.files:
            flash("Please choose a leaf image.")
            return redirect(request.url)

        file = request.files["leaf_image"]
        if file.filename == "":
            flash("No image was selected.")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Please upload a JPG, JPEG or PNG image.")
            return redirect(request.url)

        if model is None:
            flash("The trained model is not available. Please follow the README instructions to train it first.")
            return redirect(request.url)

        extension = file.filename.rsplit(".", 1)[1].lower()
        filename = secure_filename(f"{uuid.uuid4().hex}.{extension}")
        save_path = UPLOAD_FOLDER / filename
        file.save(save_path)

        try:
            image_array = prepare_image(save_path)
            probabilities = model.predict(image_array, verbose=0)[0]
            best_index = int(probabilities.argmax())
            result = {
                "disease": class_names[best_index].replace("___", " - ").replace("_", " "),
                "confidence": round(float(probabilities[best_index]) * 100, 2)
            }
            observation = get_leaf_observation(save_path)
            image_url = url_for("static", filename=f"uploads/{filename}")
        except Exception as error:
            save_path.unlink(missing_ok=True)
            flash(f"Could not process this image: {error}")
            return redirect(request.url)

    return render_template("index.html", result=result, image_url=image_url, observation=observation)

@app.errorhandler(413)
def file_too_large(error):
    flash("The image is too large. Please upload an image smaller than 5 MB.")
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
