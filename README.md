# 💵 NoteDetect AI

AI-powered Indian Currency Note Detection using OpenCV and CNN.

## Features
- 📁 Upload image to detect denomination
- 📷 Live camera detection
- 🔊 Voice announcement of result
- 📋 Detection history with clear option

## Denominations Supported
₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000

## Installation

### 1. Clone the repository
git clone https://github.com/yourusername/NoteDetect-AI.git
cd NoteDetect-AI

### 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

### 3. Install dependencies
pip install -r requirements.txt

### 4. Add your dataset
Place dataset inside dataset/ folder:
dataset/
├── training/
├── validation/
└── test/

### 5. Train the model
python train_model.py

### 6. Run the web app
python app.py

### 7. Open browser
http://localhost:5000

## Tech Stack
- Python
- OpenCV
- TensorFlow / Keras
- Flask
- HTML, CSS, JavaScript