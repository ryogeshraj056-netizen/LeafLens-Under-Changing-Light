

import os
import cv2
import joblib
import numpy as np
from skimage.feature import hog

ROOT = r"C:\Users\yoges\OneDrive\Desktop\Leaflens"

models = {
    "Old Model": os.path.join(ROOT, "models", "leaflens_model.pkl"),
    "Kaggle Model": os.path.join(ROOT, "models", "leaflens_kaggle_model.pkl")
}

test_root = os.path.join(ROOT, "datasets", "test_changing_light")

conditions = ["normal", "dim", "bright"]

for model_name, model_path in models.items():

    print("\n==============================")
    print(model_name)
    print("==============================")

    model = joblib.load(model_path)

    for condition in conditions:

        correct = 0
        total = 0

        for class_name, actual_label in [
            ("healthy", 0),
            ("diseased", 1)
        ]:

            if condition == "normal":
                folder = os.path.join(test_root, class_name)
            else:
                folder = os.path.join(test_root, condition, class_name)

            if not os.path.exists(folder):
                print("Missing folder:", folder)
                continue

            for filename in os.listdir(folder):

                path = os.path.join(folder, filename)
                image = cv2.imread(path)

                if image is None:
                    continue

                image = cv2.resize(image, (128, 128))
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                features = hog(
                    gray,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2)
                )

                prediction = model.predict(
                    np.array(features).reshape(1, -1)
                )[0]

                if prediction == actual_label:
                    correct += 1

                total += 1

        accuracy = correct / total * 100 if total else 0

        print(
            f"{condition.upper()}: "
            f"{correct}/{total} correct | "
            f"Accuracy: {accuracy:.1f}%"
        )
