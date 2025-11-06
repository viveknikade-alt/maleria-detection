import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from skimage.filters import sobel
from skimage.color import rgb2gray

# --- Configuration ---
IMG_HEIGHT = 64
IMG_WIDTH = 64
MODEL_FILENAME = 'malaria_cnn_model_binary.h5'  # ✅ 2-class trained model
EDGE_THRESHOLD = 0.01
CONFIDENCE_THRESHOLD = 0.7  # Optional: filter low-confidence predictions

# --- Load Trained Model ---
print("[INFO] Loading trained binary model...")
try:
    model = load_model(MODEL_FILENAME)
except Exception as e:
    print(f"[ERROR] Failed to load model '{MODEL_FILENAME}':", e)
    exit(1)

# --- Helper Functions ---
def is_valid_image(img_array):
    """
    Checks if the image has enough edge detail to be considered valid.
    Returns True if valid, False if too plain or unrelated.
    """
    try:
        gray = rgb2gray(img_array)
        edges = sobel(gray)
        edge_mean = np.mean(edges)
        print(f"[DEBUG] Edge mean: {edge_mean:.5f}")
        return edge_mean >= EDGE_THRESHOLD
    except Exception as e:
        print("[WARNING] Edge detection failed:", e)
        return False

def preprocess_image(img_path):
    """
    Loads and resizes the image for prediction.
    Returns a normalized image array (0-1).
    """
    img = load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img) / 255.0
    return img_array, img

def predict(img_array, confidence_threshold=CONFIDENCE_THRESHOLD):
    """
    Predicts binary class from a preprocessed image array.
    Returns label and confidence score.
    """
    img_batch = np.expand_dims(img_array, axis=0)
    probability = model.predict(img_batch, verbose=0)[0][0]
    print(f"[DEBUG] Prediction probability (Uninfected): {probability:.4f}")

    # High probability → Uninfected (class 1)
    # Low probability → Parasitized (class 0)

    if probability >= confidence_threshold:
        return "🩸 Uninfected", f"{probability:.2f}"
    elif probability < (1 - confidence_threshold):
        return "🦠 Parasitized (Infected)", f"{1 - probability:.2f}"
    else:
        return "❌ Uncertain prediction (low confidence)", f"{probability:.2f}"

def predict_image_pipeline(img_path):
    """
    Full pipeline: validate → predict → visualize.
    """
    try:
        img_array, img_display = preprocess_image(img_path)

        if not is_valid_image(img_array):
            label = "❌ Not a valid blood smear image (Too plain/unrelated)"
            confidence = "N/A"
        else:
            label, confidence = predict(img_array)

        # Display result
        plt.imshow(img_display)
        plt.title(f"Prediction: {label}\nConfidence: {confidence}")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

        print(f"[RESULT] Prediction: {label}")
        print(f"[RESULT] Confidence: {confidence}")

    except Exception as e:
        print("[ERROR] Could not process image:", e)

# --- Main Execution ---
if __name__ == "__main__":
    test_image_path = input("Enter path to test image: ").strip()

    if os.path.isfile(test_image_path):
        predict_image_pipeline(test_image_path)
    else:
        print("[ERROR] File not found. Please check the path.")
