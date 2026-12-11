
# MNIST Handwritten Digit Recognition using ANN

## Project Overview

This project recognizes handwritten digits (0-9) using an
Artificial Neural Network (ANN).

The model is trained on the MNIST dataset and deployed
as a REST API using FastAPI.

## Technologies Used

- Python 3.12
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- FastAPI
- Uvicorn
- Pillow
- Render
- Git and GitHub

## Dataset

MNIST contains:

- 60,000 training images
- 10,000 testing images
- Image dimensions: 28x28 pixels
- 10 classes (digits 0-9)

## ANN Architecture

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 784 | - |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 64 | ReLU |
| Output | 10 | Softmax |

## Project Structure

```text
mnist-ann-api/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── preprocessing.py
├── notebooks/
│   ├── 01_data_exploration.py
│   ├── 02_ann_model.py
│   ├── 03_model_evaluation.py
│   └── 04_create_test_image.py
├── mnist_ann.keras
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd mnist-ann-api
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate environment

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start FastAPI

```bash
uvicorn app.main:app --reload
```

## API Documentation

Once the API is running, visit:

http://127.0.0.1:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Welcome message |
| GET | /health | API health check |
| POST | /predict | Predict handwritten digit |

## Prediction Response

```json
{
    "predicted_digit": 7,
    "confidence": 98.65,
    "status": "success"
}
```

## Deployment

The application will be deployed using Render.

## Author

Nishant Kumar Rana
