
# ============================================================
# PROJECT: MNIST Handwritten Digit Recognition using ANN
# STEP 3: BUILD AND TRAIN ANN MODEL
# ============================================================


# 1. Import Required Libraries

import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense


# ============================================================
# 2. Load MNIST Dataset
# ============================================================

(X_train, y_train), (X_test, y_test) = mnist.load_data()


# ============================================================
# 3. Data Preprocessing
# ============================================================

# Normalize pixel values between 0 and 1

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0


# Flatten 28x28 images into 784 features

X_train = X_train.reshape(X_train.shape[0], 784)
X_test = X_test.reshape(X_test.shape[0], 784)


print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# ============================================================
# 4. Build ANN Architecture
# ============================================================

model = Sequential([

    # Input Layer
    Input(shape=(784,)),

    # Hidden Layer 1
    Dense(128, activation='relu'),

    # Hidden Layer 2
    Dense(64, activation='relu'),

    # Output Layer
    Dense(10, activation='softmax')

])


# ============================================================
# 5. Display Model Architecture
# ============================================================

model.summary()


# ============================================================
# 6. Compile ANN Model
# ============================================================

model.compile(

    # Optimizer updates model weights
    optimizer='adam',

    # Loss function for multi-class classification
    loss='sparse_categorical_crossentropy',

    # Evaluation metric
    metrics=['accuracy']

)


# ============================================================
# 7. Train ANN Model
# ============================================================

history = model.fit(

    X_train,
    y_train,

    # Number of complete passes through training data
    epochs=10,

    # Number of samples processed per update
    batch_size=32,

    # Use 20% of training data for validation
    validation_split=0.2,

    # Display training progress
    verbose=1

)


# ============================================================
# 8. Evaluate Model on Test Dataset
# ============================================================

test_loss, test_accuracy = model.evaluate(

    X_test,
    y_test,

    verbose=1

)


print("\n========== MODEL PERFORMANCE ==========")

print("Test Loss:", test_loss)

print("Test Accuracy:", test_accuracy)


# ============================================================
# 9. Plot Training and Validation Accuracy
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title("ANN Model Accuracy")

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.legend()

plt.grid()

plt.show()


# ============================================================
# 10. Plot Training and Validation Loss
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title("ANN Model Loss")

plt.xlabel("Epochs")

plt.ylabel("Loss")

plt.legend()

plt.grid()

plt.show()


# ============================================================
# 11. Save Trained Model
# ============================================================

model.save("mnist_ann.keras")

print("\nModel saved successfully as mnist_ann.keras")


# ============================================================
# 12. Test Prediction on One Image
# ============================================================

# Select one image from test dataset

sample_image = X_test[0]

# Reshape image for model prediction
sample_image = sample_image.reshape(1, 784)

# Predict probabilities
prediction = model.predict(sample_image, verbose=0)

# Get digit with highest probability
predicted_digit = np.argmax(prediction)

# Get actual digit
actual_digit = y_test[0]

print("\n========== SAMPLE PREDICTION ==========")

print("Actual Digit:", actual_digit)

print("Predicted Digit:", predicted_digit)

print("Prediction Confidence:", np.max(prediction) * 100, "%")


# ============================================================
# 13. Visualize Prediction
# ============================================================

plt.figure(figsize=(5, 5))

plt.imshow(X_test[0].reshape(28, 28), cmap='gray')

plt.title(
    f"Actual: {actual_digit} | Predicted: {predicted_digit}"
)

plt.axis('off')

plt.show()


# ============================================================
# END OF ANN MODEL TRAINING
# ============================================================
