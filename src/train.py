import os
import numpy as np
from PIL import Image
import joblib
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image

IMAGE_SIZE = (160, 160)

TRAIN_DIR = "data/train"   # keep folder with cats/ and dogs/ subfolders

def load_images():
    X = []
    y = []
    print("📌 Loading images...")

    for label, folder in enumerate(["cats", "dogs"]):
        path = os.path.join(TRAIN_DIR, folder)
        files = os.listdir(path)[:1200]   # ✔ only 1200 images per class (fast training)
        for file in files:
            img_path = os.path.join(path, file)
            img = Image.open(img_path).convert('RGB').resize(IMAGE_SIZE)
            arr = image.img_to_array(img)
            arr = preprocess_input(arr)
            X.append(arr)
            y.append(label)

    return np.array(X), np.array(y)

def main():
    # Load model for feature extraction
    feature_extractor = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")

    X, y = load_images()
    print("📌 Extracting features from images using MobileNetV2...")
    features = feature_extractor.predict(X, verbose=1)

    # Train SVM
    X_train, X_val, y_train, y_val = train_test_split(features, y, test_size=0.2, random_state=42)
    print("📌 Training LinearSVC...")
    svm = LinearSVC(max_iter=5000)
    svm.fit(X_train, y_train)

    # Evaluate accuracy
    preds = svm.predict(X_val)
    acc = accuracy_score(y_val, preds)
    print(f"🎯 Validation Accuracy: {acc * 100:.2f}%")

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump((svm, feature_extractor), "models/svm_mobilenet_model.joblib")
    print("💾 Model saved to models/svm_mobilenet_model.joblib")

if __name__ == "__main__":
    main()
