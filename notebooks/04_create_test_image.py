
# ============================================================
# CREATE SAMPLE IMAGE FOR FASTAPI TESTING
# ============================================================

from tensorflow.keras.datasets import mnist
from PIL import Image
import numpy as np

# Load MNIST testing dataset
(_, _), (X_test, y_test) = mnist.load_data()

# Select first test image
sample_image = X_test[0]

# Get actual digit
actual_digit = y_test[0]

# Convert image into PIL format
image = Image.fromarray(sample_image.astype(np.uint8))

# Save image in project root
image.save("test_digit.png")

print("Test image created successfully!")

print("Actual Digit:", actual_digit)

print("Image Shape:", sample_image.shape)

