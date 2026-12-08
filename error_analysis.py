

import os
import cv2
import csv
import joblib
import numpy as np
from skimage.feature import hog

ROOT = r"C:\Users\yoges\OneDrive\Desktop\Leaflens"

models = {
    "Old Model": "leaflens_model.pkl",
    "Kaggle Model": "leaflens_kaggle_model.pkl"
}

test_root = os.path.join(ROOT, "datasets", "test_changing_light")
conditions = ["normal", "dim", "bright"]

results = []

for model_name, model_file in models.items():

    model_path = os.path.join(ROOT, "models", model_file)
    model = joblib.load(model_path)

    for condition in conditions:

        for class_name, actual_label in [
            ("healthy", 0),
            ("diseased", 1)
        ]:

            if condition == "normal":
                folder = os.path.join(test_root, class_name)
            else:
                folder = os.path.join(test_root, condition, class_name)

            if not os.path.exists(folder):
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

                results.append([
                    model_name,
                    condition,
                    filename,
                    "Healthy" if actual_label == 0 else "Diseased",
                    "Healthy" if prediction == 0 else "Diseased",
                    "Correct" if prediction == actual_label else "Wrong"
                ])

output_path = os.path.join(ROOT, "error_analysis.csv")

with open(output_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Model", "Condition", "Image",
        "Actual", "Predicted", "Result"
    ])

    writer.writerows(results)

correct = sum(1 for row in results if row[5] == "Correct")
wrong = sum(1 for row in results if row[5] == "Wrong")

print("ERROR ANALYSIS COMPLETED!")
print("Total predictions:", len(results))
print("Correct:", correct)
print("Wrong:", wrong)
print("Saved:", output_path)

print("\nWrong Predictions:")

for row in results:
    if row[5] == "Wrong":
        print(row)

