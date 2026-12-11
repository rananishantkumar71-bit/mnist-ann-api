
# ============================================================
# PROJECT: MNIST Handwritten Digit Recognition using ANN
# STEP 5: FASTAPI APPLICATION
# ============================================================


# 1. Import Required Libraries

from fastapi import FastAPI, File, UploadFile, HTTPException

from fastapi.middleware.cors import CORSMiddleware

from tensorflow.keras.models import load_model

from PIL import Image, UnidentifiedImageError

from io import BytesIO

from pathlib import Path

import numpy as np

# Import preprocessing function
from app.preprocessing import preprocess_image


# ============================================================
# 2. Initialize FastAPI Application
# ============================================================

app = FastAPI(

    title="MNIST Digit Recognition API",

    description="Handwritten digit recognition using ANN and FastAPI",

    version="1.0.0"

)


# ============================================================
# 3. Configure CORS Middleware
# ============================================================

# Allow frontend website to communicate with this API

app.add_middleware(

    CORSMiddleware,

    allow_origins=[

        "http://127.0.0.1:5500",

        "http://localhost:5500"

    ],

    allow_credentials=False,

    allow_methods=["GET", "POST"],

    allow_headers=["*"]

)


# ============================================================
# 4. Load Trained ANN Model
# ============================================================

# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model file path
MODEL_PATH = BASE_DIR / "mnist_ann.keras"

# Load trained model only once when API starts
model = load_model(MODEL_PATH)

print("ANN Model Loaded Successfully!")


# ============================================================
# 5. Home Endpoint
# ============================================================

@app.get("/")
def home():

    return {

        "message": "Welcome to MNIST Digit Recognition API",

        "model": "Artificial Neural Network",

        "status": "API is running"

    }


# ============================================================
# 6. Health Check Endpoint
# ============================================================

@app.get("/health")
def health_check():

    return {

        "status": "healthy",

        "model_loaded": model is not None

    }



# ============================================================
# 7. PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
async def predict_digit(file: UploadFile = File(...)):

    # 1. Check declared content type
    allowed_types = ["image/jpeg", "image/png"]

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are supported."
        )

    # 2. Read uploaded file with a 5 MB limit
    contents = await file.read(5 * 1024 * 1024 + 1)

    if not contents:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(contents) > 5 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB."
        )

    # 3. Validate actual image format and dimensions
    try:

        image = Image.open(BytesIO(contents))

        if image.format not in ["JPEG", "PNG"]:

            raise HTTPException(
                status_code=400,
                detail="Invalid image format. Upload JPG or PNG."
            )

        # Prevent excessively large images
        width, height = image.size

        if width * height > 20_000_000:

            raise HTTPException(
                status_code=400,
                detail="Image dimensions are too large."
            )

        image.load()

    except HTTPException:

        raise

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    # 4. Preprocess image
    processed_image = preprocess_image(image)

    # 5. Generate prediction probabilities
    predictions = model.predict(
        processed_image,
        verbose=0
    )

    # 6. Find predicted digit
    predicted_digit = int(np.argmax(predictions[0]))

    # 7. Calculate confidence
    confidence = float(np.max(predictions[0]) * 100)

    # 8. Return API response
    return {

        "predicted_digit": predicted_digit,

        "confidence": round(confidence, 2),

        "status": "success"

    }


# ============================================================
# END OF FASTAPI APPLICATION
# ============================================================
