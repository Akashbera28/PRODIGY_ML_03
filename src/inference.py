import joblib
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image

IMAGE_SIZE = (160, 160)

svm, feature_extractor = joblib.load("models/svm_mobilenet_model.joblib")

def predict_image(image_path):
    img = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    arr = image.img_to_array(img)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)

    features = feature_extractor.predict(arr)
    pred = svm.predict(features)[0]
    return "cat" if pred == 0 else "dog"

if __name__ == "__main__":
    path = input("Enter image path: ")
    print("Prediction:", predict_image(path))
