from flask import Flask, render_template, request, jsonify
import numpy as np
import base64
import io
import os
import re
from PIL import Image, ImageOps
import tensorflow as tf

app = Flask(__name__)

# Load model at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'digit_model.h5')
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
    else:
        print("Model not found. Please run train_model.py first.")

def preprocess_image(image_data):
    """Preprocess canvas image for model prediction."""
    # Remove base64 header
    if ',' in image_data:
        image_data = image_data.split(',')[1]
    
    # Decode base64 to image
    img_bytes = base64.b64decode(image_data)
    img = Image.open(io.BytesIO(img_bytes)).convert('L')  # Grayscale
    
    # Resize to 28x28 (MNIST format)
    img = img.resize((28, 28), Image.LANCZOS)
    
    # Invert colors (canvas: white bg + black digit → MNIST: black bg + white digit)
    img = ImageOps.invert(img)
    
    # Normalize
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'}), 500
    
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data provided'}), 400
    
    try:
        img_array = preprocess_image(data['image'])
        predictions = model.predict(img_array)[0]
        digit = int(np.argmax(predictions))
        confidence = float(np.max(predictions)) * 100
        all_probs = {str(i): float(predictions[i]) * 100 for i in range(10)}
        
        return jsonify({
            'digit': digit,
            'confidence': round(confidence, 2),
            'probabilities': all_probs
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info')
def model_info():
    if model is None:
        return jsonify({'status': 'not_loaded'})
    return jsonify({
        'status': 'loaded',
        'input_shape': str(model.input_shape),
        'output_shape': str(model.output_shape)
    })

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
