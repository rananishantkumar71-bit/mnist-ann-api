
# ============================================================
# PROJECT: MNIST Handwritten Digit Recognition using ANN
# STEP 2: DATA LOADING AND PREPROCESSING
# ============================================================


# 1. Import Required Libraries

import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist


# ============================================================
# 2. Load MNIST Dataset
# ============================================================

# Load training and testing datasets
(X_train, y_train), (X_test, y_test) = mnist.load_data()


# ============================================================
# 3. Explore Dataset
# ============================================================

print("\n========== ORIGINAL DATASET ==========")

print("Training Images:", X_train.shape)
print("Training Labels:", y_train.shape)

print("Testing Images:", X_test.shape)
print("Testing Labels:", y_test.shape)

# Check first image and its corresponding label
print("\nFirst Image Shape:", X_train[0].shape)
print("First Image Label:", y_train[0])

# Check pixel values and data type
print("\nMinimum Pixel Value:", X_train.min())
print("Maximum Pixel Value:", X_train.max())
print("Data Type:", X_train.dtype)


# ============================================================
# 4. Visualize Sample Images
# ============================================================

# Create a figure containing 10 sample images
plt.figure(figsize=(12, 5))

for i in range(10):

    # Create subplot
    plt.subplot(2, 5, i + 1)

    # Display handwritten digit
    plt.imshow(X_train[i], cmap='gray')

    # Display actual digit label
    plt.title(f"Label: {y_train[i]}")

    # Hide axis
    plt.axis('off')

plt.suptitle("MNIST Handwritten Digit Samples", fontsize=16)

plt.tight_layout()
plt.show()


# ============================================================
# 5. Visualize Individual Image
# ============================================================

plt.figure(figsize=(5, 5))

plt.imshow(X_train[0], cmap='gray')

plt.title(f"Actual Digit: {y_train[0]}")

plt.colorbar()

plt.show()


# ============================================================
# 6. Normalize Dataset
# ============================================================

# Convert pixel values from uint8 to float32
# Divide by 255 to scale pixel values between 0 and 1

X_train = X_train.astype('float32') / 255.0

X_test = X_test.astype('float32') / 255.0


# Check normalized values
print("\n========== AFTER NORMALIZATION ==========")

print("Minimum Pixel Value:", X_train.min())
print("Maximum Pixel Value:", X_train.max())

print("Data Type:", X_train.dtype)


# ============================================================
# 7. Flatten Images
# ============================================================

# Convert 28x28 images into 784-dimensional feature vectors

X_train = X_train.reshape(X_train.shape[0], 784)

X_test = X_test.reshape(X_test.shape[0], 784)


# ============================================================
# 8. Final Dataset Verification
# ============================================================

print("\n========== FINAL PREPROCESSED DATASET ==========")

print("Training Images:", X_train.shape)
print("Training Labels:", y_train.shape)

print("Testing Images:", X_test.shape)
print("Testing Labels:", y_test.shape)

print("\nPixel Value Range:")
print("Minimum:", X_train.min())
print("Maximum:", X_train.max())

print("\nData Type:", X_train.dtype)

print("\nUnique Labels:", np.unique(y_train))

print("\n========== PREPROCESSING COMPLETED ==========")
