import os
import numpy as np
from PIL import Image

def load_images(folder_path, size=(64,64)):
    X = []
    y = []
    for label, category in enumerate(['cats', 'dogs']):
        category_path = os.path.join(folder_path, category)
        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)
            img = Image.open(img_path).convert('RGB').resize(size)
            X.append(np.array(img).flatten())
            y.append(label)
    X = np.array(X) / 255.0  # normalize
    y = np.array(y)
    return X, y
