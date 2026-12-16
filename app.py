
import os
import uuid

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from predict import predict_audio


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(
    BASE_DIR, "uploads"
)

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Maximum upload size: 20 MB
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    predicted_class = None
    confidence = None
    probabilities = None
    filename = None
    error = None

    # ========================================================
    # UPLOAD AUDIO
    # ========================================================

    if request.method == "POST":

        file = request.files.get("audio")

        if file is None or file.filename == "":

            error = "Please select an audio file."

            return render_template(
                "index.html",
                predicted_class=predicted_class,
                confidence=confidence,
                probabilities=probabilities,
                filename=filename,
                error=error
            )

        # Check WAV
        if not file.filename.lower().endswith(".wav"):

            error = "Only WAV files are supported."

            return render_template(
                "index.html",
                predicted_class=predicted_class,
                confidence=confidence,
                probabilities=probabilities,
                filename=filename,
                error=error
            )

        # Original filename
        filename = file.filename

        # Safe filename
        safe_name = secure_filename(
            file.filename
        )

        if not safe_name:
            safe_name = "audio.wav"

        unique_name = (
            uuid.uuid4().hex + "_" + safe_name
        )

        file_path = os.path.join(
            UPLOAD_FOLDER,
            unique_name
        )

        try:

            # Save uploaded audio
            file.save(file_path)

            # Predict
            (
                predicted_class,
                confidence,
                probabilities
            ) = predict_audio(file_path)

        except Exception as e:

            error = (
                "Error processing audio: " + str(e)
            )

        finally:

            # Remove temporary file
            if os.path.exists(file_path):
                os.remove(file_path)

    # ========================================================
    # RENDER PAGE
    # ========================================================

    return render_template(
        "index.html",
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        filename=filename,
        error=error
    )


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    print("=" * 50)
    print("CNN V2 - ANIMAL SOUND WEB")
    print("=" * 50)

    print("Open your browser:")
    print("http://127.0.0.1:5000")

    app.run(
        debug=False
    )
