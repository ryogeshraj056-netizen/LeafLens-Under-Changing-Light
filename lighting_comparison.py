
import os
import cv2
import csv
import joblib
from skimage.feature import hog

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(
    os.path.join(BASE_DIR, "models", "leaflens_model.pkl")
)

TEST_PATH = os.path.join(
    BASE_DIR, "datasets", "test_changing_light"
)

conditions = ["normal", "dim", "bright"]
classes = ["healthy", "diseased"]

results = []

for condition in conditions:

    if condition == "normal":
        folder_path = TEST_PATH
    else:
        folder_path = os.path.join(TEST_PATH, condition)

    for actual in classes:

        class_path = os.path.join(folder_path, actual)

        if not os.path.exists(class_path):
            continue

        for filename in os.listdir(class_path):

            image_path = os.path.join(class_path, filename)
            image = cv2.imread(image_path)

            if image is None:
                continue

            image = cv2.resize(image, (128, 128))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            features = hog(
                image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2)
            )

            prediction = model.predict([features])[0]
            predicted = classes[prediction]

            results.append([
                condition,
                filename,
                actual,
                predicted,
                "Correct" if actual == predicted else "Wrong"
            ])

            print(
                condition,
                "|", filename,
                "| Actual:", actual,
                "| Predicted:", predicted
            )

output_path = os.path.join(
    BASE_DIR, "lighting_comparison.csv"
)

with open(output_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Lighting",
        "Image",
        "Actual",
        "Predicted",
        "Result"
    ])

    writer.writerows(results)

print("\nLighting Comparison Completed!")
print("CSV saved:", output_path)
