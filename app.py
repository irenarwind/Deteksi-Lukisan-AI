from flask import Flask, render_template, request
from keras.models import load_model
from PIL import Image, UnidentifiedImageError
import numpy as np
import os


app = Flask(__name__)

# Batas maksimal ukuran file gambar: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# Menentukan lokasi file model
BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model_cnn_lukisan_final.keras"
)


# Memuat model CNN
model = load_model(
    MODEL_PATH,
    compile=False
)


# Format gambar yang dapat diproses
ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp",
    "bmp"
}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def predict_image(uploaded_file):
    # Membuka gambar yang diunggah
    img = Image.open(uploaded_file.stream)

    # Mengubah format warna menjadi RGB
    img = img.convert("RGB")

    # Menyesuaikan ukuran dengan input model
    img = img.resize((224, 224))

    # Mengubah gambar menjadi array float32
    img_array = np.asarray(
        img,
        dtype=np.float32
    )

    # Menambahkan dimensi batch
    # Bentuk: (224, 224, 3) menjadi (1, 224, 224, 3)
    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # Tidak menggunakan pembagian 255 karena model
    # sudah memiliki fungsi preprocess_input MobileNetV2

    prediction = model.predict(
        img_array,
        verbose=0
    )

    # Mengambil nilai output sigmoid
    probability_non_ai = float(
        prediction.reshape(-1)[0]
    )

    # Menampilkan hasil mentah di terminal
    print("Nama file:", uploaded_file.filename)
    print("Raw prediction:", probability_non_ai)

    # Mapping kelas berdasarkan folder dataset:
    # AI = 0
    # nonAI = 1
    if probability_non_ai < 0.5:
        label = "AI"
        confidence = (
            1 - probability_non_ai
        ) * 100

    else:
        label = "Non-AI"
        confidence = (
            probability_non_ai
        ) * 100

    return label, confidence


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        uploaded_file = request.files.get(
            "image"
        )

        if (
            uploaded_file is None
            or uploaded_file.filename == ""
        ):
            error = (
                "Silakan pilih gambar terlebih dahulu."
            )

        elif not allowed_file(
            uploaded_file.filename
        ):
            error = (
                "Format gambar tidak didukung. "
                "Gunakan JPG, JPEG, PNG, WEBP, "
                "atau BMP."
            )

        else:
            try:
                label, confidence = predict_image(
                    uploaded_file
                )

                result = {
                    "label": label,
                    "confidence": f"{confidence:.2f}"
                }

            except UnidentifiedImageError:
                error = (
                    "File yang dipilih bukan "
                    "gambar yang valid."
                )

            except Exception as e:
                print("Terjadi error:", e)

                error = (
                    "Gambar gagal diproses. "
                    "Silakan gunakan gambar lainnya."
                )

    return render_template(
        "index.html",
        result=result,
        error=error
    )


@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        result=None,
        error="Ukuran gambar maksimal adalah 10 MB."
    ), 413


if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False
    )