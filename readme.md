# 🌱 Houseplant Classifier 🌱

A desktop application for recognizing houseplant species using a trained deep learning model based on ResNet50V2.

---

## Features
- Drag & drop or click-to-load image interface
- Automatically predicts plant species
- Displays prediction confidence
- Celebration animation + sound (optional)
- Supports any .jpg, .jpeg, .png image

---

## Project Structure
```
houseplant-classifier
│
├─ 📂 src
│   ├─ app.py                  # GUI application
│   └─ train_model.py          # Model training script
│
├─ README.md
├─ requirements.txt
├─ LICENSE
└─ .gitignore
```

---

## 🔧 Requirements & Installation

### Clone repository
```bash
git clone https://github.com/<twoje-repo>/houseplant-classifier.git
cd houseplant-classifier
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## Model Download
The model is not included in this repository due to its size.
You can train your own model using the provided training script.

---

## Running the App
```bash
cd src
python app.py
```

Drag and drop any plant image to classify

---

## Optional sound
Place an audio file named:
```
celebration.mp3
```
in the root folder of the repo.

You may use any **CC0 / free for commercial use** audio.

---

## Training the model
If you want to retrain the model:
1. Download dataset from Kaggle:
   https://www.kaggle.com/datasets/kacpergregorowicz/house-plant-species
2. Unpack and update dataset path inside `train_model.py`
3. Run:
```bash
python src/train_model.py
```

The best model checkpoints will be saved in the main directory.


