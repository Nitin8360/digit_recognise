# app.py
"""
Flask web application for digit recognition with two input methods:
1. Mouse drawing on canvas
2. Camera input for handwritten digits

Run with: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import base64
import cv2
from PIL import Image
import io
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = 'mnist_ann_model.h5'
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✓ Model loaded from {MODEL_PATH}")
else:
    print(f"❌ Model not found at {MODEL_PATH}")
    print("Please run main.py first to train and save the model.")
    exit(1)

@app.route('/')
def index():
    """Main page with drawing canvas and camera options"""
    return render_template('index.html')

@app.route('/predict_drawing', methods=['POST'])
def predict_drawing():
    """Predict digit from canvas drawing"""
    try:
        # Get base64 image data from canvas
        image_data = request.json['image']
        
        # Remove data URL prefix
        image_data = image_data.split(',')[1]
        
        # Decode base64 to image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        
        # Resize to 28x28 (MNIST input size)
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        image_array = np.array(image)
        
        # Apply threshold to get clean binary image
        _, image_array = cv2.threshold(image_array, 128, 255, cv2.THRESH_BINARY)
        
        # Invert colors (canvas is black on white, MNIST is white on black)
        image_array = 255 - image_array
        
        # Find contours to center the digit
        contours, _ = cv2.findContours(image_array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get bounding rectangle of largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Extract digit with padding
            padding = 2
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image_array.shape[1] - x, w + 2*padding)
            h = min(image_array.shape[0] - y, h + 2*padding)
            
            digit_roi = image_array[y:y+h, x:x+w]
            
            # Resize maintaining aspect ratio
            if w > h:
                new_w = 20
                new_h = int(20 * h / w) if w > 0 else 20
            else:
                new_h = 20
                new_w = int(20 * w / h) if h > 0 else 20
            
            new_w = max(1, min(20, new_w))
            new_h = max(1, min(20, new_h))
            
            digit_resized = cv2.resize(digit_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # Center in 28x28 image
            final_image = np.zeros((28, 28), dtype=np.uint8)
            start_x = (28 - new_w) // 2
            start_y = (28 - new_h) // 2
            final_image[start_y:start_y+new_h, start_x:start_x+new_w] = digit_resized
            
            image_array = final_image
        else:
            # No contours found, use simple resize
            image_array = cv2.resize(image_array, (28, 28))
        
        # Normalize
        image_array = image_array.astype(np.float32) / 255.0
        
        # Reshape for model input
        image_array = image_array.reshape(1, 28, 28)
        
        # Make prediction
        predictions = model.predict(image_array)
        predicted_digit = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]) * 100)
        
        # Get all probabilities for display
        probabilities = [float(p * 100) for p in predictions[0]]
        
        return jsonify({
            'success': True,
            'predicted_digit': int(predicted_digit),
            'confidence': round(confidence, 2),
            'probabilities': probabilities
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/predict_camera', methods=['POST'])
def predict_camera():
    """Predict digit from camera image"""
    try:
        # Get base64 image data from camera
        image_data = request.json['image']
        
        # Remove data URL prefix
        image_data = image_data.split(',')[1]
        
        # Decode base64 to image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Convert to OpenCV format for preprocessing
        opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Convert to grayscale
        gray = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur and threshold to get binary image
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return jsonify({
                'success': False,
                'error': 'No digit detected in the image'
            })
        
        # Get the largest contour (assuming it's the digit)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Extract digit region with some padding
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(gray.shape[1] - x, w + 2 * padding)
        h = min(gray.shape[0] - y, h + 2 * padding)
        
        digit_roi = thresh[y:y+h, x:x+w]
        
        # Resize maintaining aspect ratio (like MNIST)
        if w > h:
            new_w = 20
            new_h = int(20 * h / w) if w > 0 else 20
        else:
            new_h = 20
            new_w = int(20 * w / h) if h > 0 else 20
        
        new_w = max(1, min(20, new_w))
        new_h = max(1, min(20, new_h))
        
        digit_resized = cv2.resize(digit_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Center in 28x28 image
        final_image = np.zeros((28, 28), dtype=np.uint8)
        start_x = (28 - new_w) // 2
        start_y = (28 - new_h) // 2
        final_image[start_y:start_y+new_h, start_x:start_x+new_w] = digit_resized
        
        # Normalize
        digit_array = final_image.astype(np.float32) / 255.0
        
        # Reshape for model input
        digit_array = digit_array.reshape(1, 28, 28)
        
        # Make prediction
        predictions = model.predict(digit_array)
        predicted_digit = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]) * 100)
        
        # Get all probabilities for display
        probabilities = [float(p * 100) for p in predictions[0]]
        
        return jsonify({
            'success': True,
            'predicted_digit': int(predicted_digit),
            'confidence': round(confidence, 2),
            'probabilities': probabilities
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)