import os
import io
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model

# --- Configuration ---
# Standard input size for Teachable Machine Image Models
TARGET_SIZE = (224, 224)
MODEL_PATH = 'model/keras_model.h5'
LABELS_PATH = 'model/labels.txt'

# --- Initialization ---
app = Flask(__name__)
model = None
class_labels = []

def load_tm_model():
    """Loads the Keras model and the class labels once at startup."""
    global model
    global class_labels
    
    # 1. Load the Keras Model
    print(" * Loading Keras model...")
    try:
        # We set compile=False as the model is already trained
        model = load_model(MODEL_PATH, compile=False) 
        print(" * Model loaded successfully.")
    except Exception as e:
        print(f"ERROR: Failed to load model from {MODEL_PATH}: {e}")
        return
        
    # 2. Load the Class Labels
    print(" * Loading class labels...")
    try:
        with open(LABELS_PATH, 'r') as f:
            # Parses lines like "0 ClassName" to just "ClassName"
            class_labels = [line.strip().split(' ', 1)[-1] for line in f.readlines()]
        print(f" * Labels loaded: {class_labels}")
    except Exception as e:
        print(f"ERROR: Failed to load labels from {LABELS_PATH}: {e}")

def preprocess_image(image):
    """
    Pre-processes the image for model prediction.
    Resizing, Normalization, and adding the batch dimension are essential.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Resize the image to 224x224 (The model's input requirement)
    image = image.resize(TARGET_SIZE)
    
    # Convert to NumPy array
    image_array = np.asarray(image, dtype=np.float32)
    
    # Normalize the image: TM standard is (x / 127.5) - 1
    normalized_array = (image_array / 127.5) - 1
    
    # Add batch dimension (1, 224, 224, 3)
    input_data = np.expand_dims(normalized_array, axis=0)
    
    return input_data

# **IMPORTANT**: Load the model when the application context is created
with app.app_context():
    load_tm_model()

# --- API Routes ---

@app.route('/', methods=['GET'])
def home():
    """Simple health check endpoint."""
    return jsonify({
        "status": "success",
        "message": "Teachable Machine Image Classifier API is ready.",
        "model_loaded": model is not None,
        "classes": class_labels
    })

@app.route('/predict', methods=['POST'])
def predict():
    """The main endpoint for image classification."""
    
    # Check for file presence
    if 'file' not in request.files:
        return jsonify({"error": "No 'file' key found in the request"}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if model is None or not class_labels:
        return jsonify({"error": "Model not loaded on server."}), 503

    try:
        # 1. Read the image and open with PIL
        image_stream = file.read()
        image = Image.open(io.BytesIO(image_stream))

        # 2. Pre-process the image
        processed_image = preprocess_image(image)

        # 3. Predict
        predictions = model.predict(processed_image)
        
        # 4. Extract result: finds the index with the highest probability
        class_probs = predictions[0]
        max_prob_index = np.argmax(class_probs)
        confidence = class_probs[max_prob_index]
        
        # Get the class label name
        predicted_label = class_labels[max_prob_index]
        
        response = {
            "status": "success",
            "prediction": predicted_label,
            # Convert NumPy types to standard Python floats for JSON serialization
            "confidence": float(confidence), 
            "all_predictions": {class_labels[i]: float(class_probs[i]) for i in range(len(class_labels))}
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({"error": f"Internal server error during prediction: {e}"}), 500

# The local run block is for development only. Render uses Gunicorn via the Procfile.
if __name__ == '__main__':
    # Use 0.0.0.0 host for compatibility across systems
    app.run(host='0.0.0.0', port=5000)