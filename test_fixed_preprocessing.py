# test_fixed_preprocessing.py
"""
Test the improved preprocessing logic to ensure it works correctly
"""
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import base64
import io

# Load model
model = tf.keras.models.load_model('mnist_ann_model.h5')

def preprocess_drawing_improved(image_path):
    """Improved preprocessing that matches the web app"""
    # Load image
    image = Image.open(image_path).convert('L')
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
    
    return image_array

# Test with available images
import os
test_images = ['6.png', '66.png', '8.png']

for img_path in test_images:
    if os.path.exists(img_path):
        print(f"\\nTesting: {img_path}")
        
        # Process image
        processed = preprocess_drawing_improved(img_path)
        
        # Make prediction
        prediction = model.predict(processed.reshape(1, 28, 28), verbose=0)
        predicted_digit = np.argmax(prediction[0])
        confidence = np.max(prediction[0]) * 100
        
        print(f"Predicted: {predicted_digit} (confidence: {confidence:.1f}%)")
        
        # Save processed image for visual inspection
        cv2.imwrite(f'processed_{img_path}', (processed * 255).astype(np.uint8))

print("\\n✅ Preprocessing test complete! Check processed_*.png files to see how images are processed.")