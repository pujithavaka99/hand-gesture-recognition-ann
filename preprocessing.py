# ==========================================
# Hand Gesture Recognition - Preprocessing
# ==========================================

import os
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.utils import to_categorical


# Dataset Path
DATASET_PATH = "dataset/ann_train_val"


def load_dataset():

    data = []

    # Read all JSON files
    for file in os.listdir(DATASET_PATH):

        if file.endswith(".json"):

            file_path = os.path.join(DATASET_PATH, file)

            with open(file_path, "r") as f:
                json_data = json.load(f)

            # Read every sample
            for sample in json_data.values():

                labels = sample["labels"]
                landmarks = sample["landmarks"]

                # Handle multiple hands
                for label, hand in zip(labels, landmarks):

                    # Skip invalid hands
                    if len(hand) != 21:
                        continue

                    features = []

                    for point in hand:
                        features.append(point[0])
                        features.append(point[1])

                    features.append(label)

                    data.append(features)

    # Column Names
    columns = []

    for i in range(1, 22):
        columns.append(f"L{i}_x")
        columns.append(f"L{i}_y")

    columns.append("Label")

    df = pd.DataFrame(data, columns=columns)

    return df


def preprocess_data(df):

    # Remove Duplicate Records
    df = df.drop_duplicates()

    # Input and Output
    X = df.drop("Label", axis=1)
    y = df["Label"]

    # Label Encoding
    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(y)

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Feature Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # One Hot Encoding
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        label_encoder
    )


if __name__ == "__main__":

    df = load_dataset()

    print("Dataset Shape :", df.shape)

    X_train, X_test, y_train, y_test, scaler, label_encoder = preprocess_data(df)

    print("Training Shape :", X_train.shape)
    print("Testing Shape  :", X_test.shape)