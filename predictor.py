# ==========================================
# Hand Gesture Prediction Module
# ==========================================

import joblib
import numpy as np

from tensorflow.keras.models import load_model

# Load saved files
model = load_model("models/hand_gesture_ann_model.keras")

scaler = joblib.load("models/scaler.pkl")

label_encoder = joblib.load("models/label_encoder.pkl")


def predict_gesture(features):

    # Convert list to numpy array
    features = np.array(features).reshape(1, -1)

    # Scale features
    features = scaler.transform(features)

    # Predict
    prediction = model.predict(features, verbose=0)

    # Highest probability
    class_index = np.argmax(prediction)

    confidence = float(np.max(prediction))

    gesture = label_encoder.inverse_transform([class_index])[0]

    return gesture, confidence