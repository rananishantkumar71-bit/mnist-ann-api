
# ============================================================
# PROJECT: MNIST Handwritten Digit Recognition using ANN
# STEP 5: IMAGE PREPROCESSING FOR FASTAPI
# ============================================================

# Import required libraries

import numpy as np

from PIL import Image, ImageOps


def preprocess_image(image: Image.Image):

    """
    Preprocess uploaded handwritten digit image
    into the format expected by our ANN model.
    """

    # 1. Convert image into grayscale
    image = ImageOps.grayscale(image)

    # 2. Detect background brightness using border pixels
    image_array = np.array(image)

    border_pixels = np.concatenate([
        image_array[0, :],
        image_array[-1, :],
        image_array[:, 0],
        image_array[:, -1]
    ])

    # 3. MNIST uses black background and white digits.
    # Invert images that have a bright background.
    if np.median(border_pixels) > 127:
        image = ImageOps.invert(image)

    # 4. Resize image to 28x28 pixels
    image = image.resize((28, 28), Image.Resampling.LANCZOS)

    # 5. Convert image into NumPy array
    image_array = np.array(image)

    # 6. Normalize pixel values between 0 and 1
    image_array = image_array.astype("float32") / 255.0

    # 7. Flatten image into 784 features
    image_array = image_array.reshape(1, 784)

    return image_array
