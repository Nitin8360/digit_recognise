# debug_preprocessing.py
"""
Debug script to test image preprocessing and identify issues with canvas/camera input
"""
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import cv2

# Load model
model = tf.keras.models.load_model('mnist_ann_model.h5')

def test_preprocessing_methods(image_path):
    """Test different preprocessing approaches"""
    print(f"Testing image: {image_path}")
    
    # Load original image
    original = Image.open(image_path).convert('L')
    print(f"Original size: {original.size}")
    
    # Method 1: Current web app approach
    img1 = original.resize((28, 28), Image.Resampling.LANCZOS)
    arr1 = np.array(img1)
    arr1 = 255 - arr1  # Invert colors
    arr1 = arr1 / 255.0
    
    # Method 2: Better preprocessing with thresholding
    img2 = original.resize((28, 28), Image.Resampling.LANCZOS)
    arr2 = np.array(img2)
    # Apply threshold to get clean binary image
    _, arr2 = cv2.threshold(arr2, 128, 255, cv2.THRESH_BINARY)
    arr2 = 255 - arr2  # Invert if needed
    arr2 = arr2 / 255.0
    
    # Method 3: Center and pad approach (like MNIST)
    img3 = np.array(original)
    # Threshold
    _, img3 = cv2.threshold(img3, 128, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours to get bounding box
    contours, _ = cv2.findContours(img3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # Get bounding rectangle of largest contour
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Extract digit with some padding
        padding = 5
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(img3.shape[1] - x, w + 2*padding)
        h = min(img3.shape[0] - y, h + 2*padding)
        
        digit_roi = img3[y:y+h, x:x+w]
        
        # Resize maintaining aspect ratio
        if w > h:
            new_w = 20
            new_h = int(20 * h / w)
        else:
            new_h = 20
            new_w = int(20 * w / h)
        
        digit_resized = cv2.resize(digit_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # Center in 28x28 image
        arr3 = np.zeros((28, 28), dtype=np.uint8)
        start_x = (28 - new_w) // 2
        start_y = (28 - new_h) // 2
        arr3[start_y:start_y+new_h, start_x:start_x+new_w] = digit_resized
        arr3 = arr3 / 255.0
    else:
        arr3 = np.zeros((28, 28))
    
    # Test all methods
    methods = [
        ("Method 1 (Current)", arr1),
        ("Method 2 (Threshold)", arr2), 
        ("Method 3 (Center+Pad)", arr3)
    ]
    
    # Visualize and predict
    plt.figure(figsize=(15, 5))
    
    for i, (name, arr) in enumerate(methods):
        # Reshape for prediction
        test_arr = arr.reshape(1, 28, 28)
        prediction = model.predict(test_arr, verbose=0)
        predicted_digit = np.argmax(prediction[0])
        confidence = np.max(prediction[0]) * 100
        
        # Plot
        plt.subplot(1, 3, i+1)
        plt.imshow(arr, cmap='gray')
        plt.title(f'{name}\nPredicted: {predicted_digit} ({confidence:.1f}%)')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'preprocessing_debug_{image_path.replace(".", "_")}.png', dpi=150, bbox_inches='tight')
    print(f"Saved debug visualization: preprocessing_debug_{image_path.replace('.', '_')}.png")

# Test with existing images
import os
for img_file in ['6.png', '66.png', '8.png']:
    if os.path.exists(img_file):
        test_preprocessing_methods(img_file)
        print("-" * 50)