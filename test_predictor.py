import joblib
from predictor import predict_gesture

sample = joblib.load("sample.pkl")

gesture, confidence = predict_gesture(sample)

print("Gesture :", gesture)
print("Confidence :", confidence)