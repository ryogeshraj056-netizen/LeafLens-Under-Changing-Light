
import os
import sys
import joblib
import cv2
import numpy as np

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.dirname(__file__))

from data_collection import X, y

def extract_features(images):
    features = []

    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        feature = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2)
        )

        features.append(feature)

    return np.array(features)

X_features = extract_features(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_features,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = SVC(kernel="linear")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(
    y_test,
    predictions,
    target_names=["Healthy", "Diseased"],
    zero_division=0
))

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/leaflens_model.pkl")

print("Model saved successfully!")
