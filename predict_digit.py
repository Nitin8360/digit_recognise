import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained model
model = load_model("mnist_ann_model.h5")

# Load image (must be 28x28)
img = Image.open("66.png").convert("L")   # L = grayscale
img = img.resize((28, 28))

# Convert to array
img_arr = np.array(img)

# Invert colors if needed (MNIST digits are white on black)
img_arr = 255 - img_arr

# Normalize
img_arr = img_arr / 255.0

# Reshape for model: (1, 28, 28)
img_arr = img_arr.reshape(1, 28, 28)

# Predict
pred = model.predict(img_arr)
digit = np.argmax(pred)

print("Predicted Digit:", digit)
