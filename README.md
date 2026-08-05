# ✋ Hand Gesture Recognition using MediaPipe Hands and Artificial Neural Network (ANN)

## 📌 Project Overview

This project is a real-time **Hand Gesture Recognition System** that recognizes predefined hand gestures from uploaded images and live webcam input. The system uses **MediaPipe Hands** to extract hand landmarks and an **Artificial Neural Network (ANN)** to classify the gestures.

The application is built using **Python**, **TensorFlow/Keras**, **OpenCV**, **MediaPipe**, and **Streamlit**.

---

## 🌐 Live Demo

**Streamlit App:** https://your-app-name.streamlit.app

## 🎯 Features

- 📷 Hand Gesture Recognition from Uploaded Images
- 🎥 Real-Time Webcam Gesture Recognition
- 🤖 Artificial Neural Network (ANN) Classification
- 🖐 MediaPipe Hands Landmark Detection
- 📊 Confidence Score Display
- 🎨 Interactive Streamlit Web Application
- ⚡ Fast Real-Time Prediction

---

## 🛠 Technologies Used

- Python
- Streamlit
- OpenCV
- MediaPipe Hands
- TensorFlow / Keras
- NumPy
- Scikit-learn
- Joblib

---

## 📂 Dataset

- **Dataset Name:** HaGRID (Hand Gesture Recognition Dataset)
- **Source:** Kaggle
- **Type:** Hand Gesture Images with JSON Annotations
- **Classes:** 19 Hand Gestures

---

## 🖐 Supported Gestures

- 👍 Like
- 👎 Dislike
- ✊ Fist
- 🖐 Palm
- ✌ Peace
- 👌 OK
- 🤘 Rock
- 🤙 Call
- 🔇 Mute
- ✋ Stop
- ✋ Stop Inverted
- ☝ One
- 🤟 Three
- 🖖 Four
- ✌ Two Up
- ✌ Two Up Inverted
- ❌ No Gesture

---

## ⚙️ Project Workflow

```text
Input Image / Webcam
          │
          ▼
OpenCV Image Processing
          │
          ▼
MediaPipe Hands
          │
          ▼
21 Hand Landmarks
          │
          ▼
42 Landmark Features
          │
          ▼
Feature Scaling
          │
          ▼
Artificial Neural Network
          │
          ▼
Softmax Classification
          │
          ▼
Gesture Prediction
          │
          ▼
Display Result
```

---

## 🧠 Model Architecture

```
Input Layer (42 Features)
        │
        ▼
Dense Layer (64 Neurons, ReLU)
        │
        ▼
Dense Layer (32 Neurons, ReLU)
        │
        ▼
Output Layer (19 Neurons, Softmax)
```

---

## 📁 Project Structure

```
Hand_Gesture_Recognition/
│
├── app.py
├── predictor.py
├── mediapipe_utils.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── hand_gesture_ann_model.keras
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
└── dataset/
```

---

## 🚀 Installation

### Clone the Repository

```bash
git clone https://github.com/pujithavaka99/hand-gesture-recognition-ann.git
```

### Navigate to the Project

```bash
cd hand-gesture-recognition-ann
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

---

## 📊 Model Pipeline

1. Load Image or Webcam Frame
2. Detect Hand using MediaPipe Hands
3. Extract 21 Hand Landmarks
4. Generate 42 Landmark Features
5. Scale Features
6. Predict Gesture using ANN
7. Display Gesture with Confidence Score

---

## 🔮 Future Enhancements

- Dynamic Gesture Recognition
- Sign Language Translation
- Mobile Application
- Smart Home Automation
- Gesture-Based Virtual Mouse
- Voice Feedback

---

## 👩‍💻 Author

**Vaka Pujitha**

MCA – Artificial Intelligence & Machine Learning

---

## 📜 License

This project is developed for educational and research purposes.