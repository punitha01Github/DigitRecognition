# Handwritten Digit Recognition System
> CNN-based real-time digit recognition with Flask web interface

---

## Project Structure

```
digit_recognition/
├── app.py                  # Flask web application (backend)
├── train_model.py          # CNN model training script
├── requirements.txt        # Python dependencies
├── model/
│   └── digit_model.h5      # Saved model (generated after training)
├── static/
│   ├── css/
│   │   └── style.css       # Frontend stylesheet
│   └── js/
│       └── app.js          # Frontend JavaScript (canvas + API calls)
└── templates/
    └── index.html          # Main HTML page
```

---

## Setup & Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model (one-time)
```bash
python train_model.py
```
This downloads the MNIST dataset (~12 MB) and trains the CNN.
Expect **~99% test accuracy** in a few minutes.
The model is saved to `model/digit_model.h5`.

### 3. Start the Web App
```bash
python app.py
```
Open your browser at: **http://localhost:5000**

---

## How It Works

| Layer | Details |
|-------|---------|
| Input | 28×28 grayscale image |
| Conv Block 1 | 2× Conv2D(32) + BatchNorm + MaxPool + Dropout |
| Conv Block 2 | 2× Conv2D(64) + BatchNorm + MaxPool + Dropout |
| Classifier | Dense(256) + BatchNorm + Dropout → Dense(10, softmax) |

- Draw a digit (0–9) on the canvas
- Click **ANALYZE DIGIT**
- The canvas is exported as PNG → sent to `/predict` endpoint
- Flask preprocesses image to 28×28 grayscale (MNIST format)
- CNN predicts digit with confidence scores
- Results shown with confidence bar chart

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main web interface |
| `/predict` | POST | Predict digit from base64 image |
| `/model_info` | GET | Model load status |

---

## Tech Stack
- **Model**: TensorFlow / Keras CNN
- **Backend**: Python + Flask
- **Frontend**: HTML5 Canvas + Vanilla JS
- **Dataset**: MNIST (60,000 training images)
