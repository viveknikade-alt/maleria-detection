from flask import Flask, render_template, request, redirect, url_for
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from werkzeug.utils import secure_filename

# --- Configuration ---
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

MODEL_FILENAME = 'malaria_cnn_model_binary.h5'
AUTOENCODER_FILENAME = 'malaria_autoencoder.h5'

IMG_HEIGHT, IMG_WIDTH = 64, 64
CONFIDENCE_THRESHOLD = 0.7
RECONSTRUCTION_THRESHOLD = 0.01  # Threshold for unrelated image detection

# --- Load models ---
print("[INFO] Loading models...")
model = load_model(MODEL_FILENAME)
autoencoder = load_model(AUTOENCODER_FILENAME, compile=False)  # 👈 Prevent metric deserialization error

# --- Helper Functions ---
def preprocess_image(img_path):
    img = load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img) / 255.0
    return img_array

def is_unrelated_image(img_array):
    try:
        img_batch = np.expand_dims(img_array, axis=0)
        reconstructed = autoencoder.predict(img_batch, verbose=0)
        mse = np.mean((img_batch - reconstructed) ** 2)
        print(f"[DEBUG] Reconstruction MSE: {mse:.5f}")
        return mse > RECONSTRUCTION_THRESHOLD
    except Exception as e:
        print("[WARNING] Autoencoder check failed:", e)
        return True

def predict_image(img_path):
    try:
        img_array = preprocess_image(img_path)

        if is_unrelated_image(img_array):
            return "❌ Not a valid blood smear image (Unrelated or Out-of-Distribution)", img_path

        img_array_expanded = np.expand_dims(img_array, axis=0)
        prediction = model.predict(img_array_expanded, verbose=0)[0][0]
        print(f"[DEBUG] Prediction probability (Uninfected): {prediction:.4f}")

        if prediction >= CONFIDENCE_THRESHOLD:
            label = f"🩸 Uninfected — {prediction:.2f}"
        elif prediction <= (1 - CONFIDENCE_THRESHOLD):
            label = f"🦠 Parasitized (Infected) — {(1 - prediction):.2f}"
        else:
            label = f"❌ Prediction uncertain (Confidence: {prediction:.2f})"

        return label, img_path

    except Exception as e:
        print("[ERROR] Prediction failed:", e)
        return "❌ Prediction error", img_path

# --- Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload():
    file = request.files.get('file')
    if not file:
        return redirect(url_for('index'))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    result, image_path = predict_image(filepath)
    image_url = url_for('static', filename=f"uploads/{filename}")
    return render_template('result.html', result=result, image_url=image_url)

# --- Main ---
if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)
