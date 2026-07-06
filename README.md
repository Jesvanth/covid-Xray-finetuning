# COVID-19 Chest X-Ray Classification using Deep Learning

## Project Overview

This project presents an end-to-end deep learning solution for classifying chest X-ray images using **Transfer Learning with VGG16**. The model is designed to distinguish between different chest conditions, including **COVID-19**, **Normal**, and **Viral Pneumonia**, to support early diagnosis.

The project includes model training, evaluation, deployment through a REST API using **FastAPI**, and an interactive web application built with **Streamlit** for real-time predictions.

---

## Features

- Transfer Learning using **VGG16**
- Fine-tuning for improved classification performance
- Image preprocessing and normalization
- Model evaluation with multiple performance metrics
- Confusion Matrix and Classification Report
- Real-time image prediction
- REST API using FastAPI
- Interactive Streamlit web application

---

## Project Structure

```text
covid-Xray-finetuning/
│
├── app/
│   └── main.py
│
├── fronted/
│   └── streamlit_app.py
│
├── models/
│   └── vgg16_model.keras
│
├── notebooks/
│   └── eda.ipynb
│
├── src/
│   ├── predict.py
│   ├── preprocess.py
│   ├── evaluate.py
│   └── train.py
│
├── requirements.txt
├── README.md
└── runtime.txt
```

---

## Model Architecture

The model is built using **VGG16** pretrained on ImageNet.

### Base Model

- VGG16 (ImageNet pretrained)
- Top classification layers removed (`include_top=False`)
- Feature extraction with frozen convolutional layers

### Custom Classification Head

- GlobalAveragePooling2D
- Flatten
- Dense (256, ReLU)
- Dropout (0.5)
- Dense (256, ReLU)
- Dropout (0.5)
- Softmax Output Layer

---

## Dataset

The model was trained using the **COVID-19 Radiography Dataset**.

### Classes

- COVID-19
- Normal
- Viral Pneumonia

### Dataset Split

- Training Set
- Validation/Test Set

---

## Data Preprocessing

The preprocessing pipeline includes:

- Image resizing to **224 × 224**
- Pixel normalization (`1./255`)
- Batch generation using `ImageDataGenerator`
- Optional data augmentation during training

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Model | VGG16 |
| Input Size | 224 × 224 |
| Batch Size | 32 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Sparse Categorical Crossentropy |
| Metric | Accuracy |

### Callbacks

- **ModelCheckpoint**
  - Saves the best model based on validation accuracy.

- **EarlyStopping**
  - Stops training when validation loss stops improving.
  - Restores the best model weights.

---

## Model Evaluation

The trained model was evaluated using:

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss
- Confusion Matrix
- Classification Report

---

## Results

The model achieved:

- Validation Accuracy of approximately **98%**
- Strong performance in distinguishing between COVID-19, Normal, and Viral Pneumonia chest X-ray images.

---

## Visualizations

The project includes several visualizations:

- Training vs Validation Accuracy
- Training vs Validation Loss
- Normalized Confusion Matrix
- Sample Predictions
- Prediction Confidence Scores

---

## Model Saving

The best-performing model is automatically saved during training using:

```python
ModelCheckpoint("models/vgg16_model.keras")
```

---

## FastAPI Integration

A REST API was developed using **FastAPI** for serving the trained model.

### Available Endpoints

### Home

```
GET /
```

Returns:

```json
{
  "message": "COVID X-ray Classification API is running"
}
```

### Prediction

```
POST /predict
```

Upload a chest X-ray image and receive the predicted class with its confidence score.

Run the API:

```bash
uvicorn api.main:app --reload
```

---

## Streamlit Application

A user-friendly web application was built using **Streamlit**.

Users can:

- Upload a chest X-ray image
- Predict the image class
- Display prediction confidence
- View prediction results instantly

Run the application:

```bash
streamlit run app/streamlit_app.py
```

---

## Technologies Used

- Python
- TensorFlow / Keras
- VGG16
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- FastAPI
- Uvicorn
- Streamlit

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd covid-Xray-finetuning
```

Create a virtual environment:

```bash
python -m venv covid_xray
```

Activate it:

### Windows

```bash
covid_xray\Scripts\activate
```

### Linux / macOS

```bash
source covid_xray/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Future Improvements

- Support additional lung diseases
- Grad-CAM visualization for explainability
- Docker deployment
- Cloud deployment
- Batch image prediction
- Model optimization for faster inference

---
