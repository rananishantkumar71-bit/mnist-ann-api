
# ============================================================
# PROJECT: MNIST Handwritten Digit Recognition using ANN
# STEP 4: MODEL EVALUATION
# ============================================================


# 1. Import Required Libraries

import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# 2. Load MNIST Testing Dataset
# ============================================================

# Load MNIST dataset
(_, _), (X_test, y_test) = mnist.load_data()


# ============================================================
# 3. Preprocess Testing Data
# ============================================================

# Normalize pixel values between 0 and 1
X_test = X_test.astype('float32') / 255.0

# Flatten images into 784 features
X_test = X_test.reshape(X_test.shape[0], 784)

print("Testing Data Shape:", X_test.shape)
print("Testing Labels Shape:", y_test.shape)


# ============================================================
# 4. Load Trained ANN Model
# ============================================================

# Load previously saved model
model = load_model("mnist_ann.keras")

print("\nANN Model Loaded Successfully!")

# Display model architecture
model.summary()


# ============================================================
# 5. Generate Predictions
# ============================================================

# Predict probabilities for all test images
y_pred_prob = model.predict(X_test, verbose=1)

# Convert probabilities into predicted class labels
y_pred = np.argmax(y_pred_prob, axis=1)


# ============================================================
# 6. Calculate Accuracy
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL ACCURACY ==========")

print("Test Accuracy:", accuracy)

print("Test Accuracy (%):", accuracy * 100)


# ============================================================
# 7. Classification Report
# ============================================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        digits=4
    )
)


# ============================================================
# 8. Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

print("\n========== CONFUSION MATRIX ==========")

print(cm)

# Visualize confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    cmap='Blues',
    ax=ax,
    values_format='d'
)

plt.title("MNIST ANN Confusion Matrix")

plt.show()


# ============================================================
# 9. Identify Incorrect Predictions
# ============================================================

# Find indices where prediction is incorrect
incorrect_indices = np.where(y_test != y_pred)[0]

print("\n========== INCORRECT PREDICTIONS ==========")

print("Total Incorrect Predictions:", len(incorrect_indices))

print("Total Correct Predictions:", len(y_test) - len(incorrect_indices))


# ============================================================
# 10. Visualize Incorrect Predictions
# ============================================================

# Display first 10 incorrect predictions
num_images = min(10, len(incorrect_indices))

if num_images > 0:

    plt.figure(figsize=(12, 6))

    for i in range(num_images):

        # Get incorrect image index
        idx = incorrect_indices[i]

        # Create subplot
        plt.subplot(2, 5, i + 1)

        # Reshape flattened image to 28x28
        image = X_test[idx].reshape(28, 28)

        # Display image
        plt.imshow(image, cmap='gray')

        # Display actual and predicted labels
        plt.title(
            f"Actual: {y_test[idx]}\nPredicted: {y_pred[idx]}"
        )

        plt.axis('off')

    plt.suptitle("Incorrectly Classified Images")

    plt.tight_layout()

    plt.show()


# ============================================================
# 11. Display Correct Predictions
# ============================================================

plt.figure(figsize=(12, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(
        X_test[i].reshape(28, 28),
        cmap='gray'
    )

    plt.title(
        f"Actual: {y_test[i]}\nPredicted: {y_pred[i]}"
    )

    plt.axis('off')

plt.suptitle("Correctly Classified Sample Images")

plt.tight_layout()

plt.show()


# ============================================================
# 12. Final Evaluation Summary
# ============================================================

print("\n========== FINAL EVALUATION SUMMARY ==========")

print("Total Testing Images:", len(y_test))

print("Correct Predictions:", np.sum(y_test == y_pred))

print("Incorrect Predictions:", len(incorrect_indices))

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\n========== EVALUATION COMPLETED ==========")
