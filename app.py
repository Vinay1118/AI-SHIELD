
import os
import re
import sys
import uuid
import subprocess

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED = {"png", "jpg", "jpeg", "webp"}


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    file = request.files.get("image")
    module = request.form.get("module")

    if not file or not file.filename:
        return render_template(
            "index.html", error="Please select an image."
        )

    if "." not in file.filename:
        return render_template(
            "index.html", error="Invalid image filename."
        )

    extension = file.filename.rsplit(".", 1)[1].lower()

    if extension not in ALLOWED:
        return render_template(
            "index.html",
            error="Upload PNG, JPG, JPEG or WEBP only."
        )

    if module not in ("adversarial", "deepfake"):
        return render_template(
            "index.html", error="Select a detection module."
        )

    original_name = secure_filename(file.filename)
    filename = f"{uuid.uuid4().hex}.{extension}"
    path = os.path.join(UPLOAD_FOLDER, filename)

    file.save(path)
    image_url = "/" + path

    script = (
        "detection/detect.py"
        if module == "adversarial"
        else "deepfake/predict.py"
    )

    try:
        process = subprocess.run(
            [sys.executable, script, path],
            capture_output=True,
            text=True,
            timeout=120
        )

        if process.returncode != 0:
            error_message = process.stderr or "Detection failed."
            return render_template(
                "index.html", error=error_message
            )

        output = process.stdout

        prediction = re.search(
            r"Prediction:\s*(.+)", output, re.I
        )
        confidence = re.search(
            r"Confidence:\s*([\d.]+)%", output, re.I
        )
        accuracy = re.search(
            r"Model validation accuracy:\s*([\d.]+)%",
            output, re.I
        )

        result = {
            "module": module,
            "prediction": (
                prediction.group(1).strip().upper()
                if prediction else "NOT AVAILABLE"
            ),
            "confidence": (
                confidence.group(1)
                if confidence else "Not available"
            ),
            "accuracy": (
                accuracy.group(1) if accuracy else None
            ),
            "raw": output
        }

        return render_template(
            "result.html",
            result=result,
            image_url=image_url,
            filename=original_name
        )

    except subprocess.TimeoutExpired:
        return render_template(
            "index.html",
            error="Analysis timed out. Please try another image."
        )

    except Exception as exc:
        return render_template(
            "index.html",
            error=f"An error occurred: {exc}"
        )


@app.errorhandler(413)
def too_large(error):
    return render_template(
        "index.html",
        error="Image is too large. Maximum size is 10 MB."
    ), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
