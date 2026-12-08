
import os
import cv2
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

for condition in conditions:

    if condition == "normal":
        condition_path = TEST_PATH
    else:
        condition_path = os.path.join(TEST_PATH, condition)

    correct = 0
    total = 0

    print(f"\n--- {condition.upper()} LIGHT TESTING ---")

    for actual in classes:

        folder = os.path.join(condition_path, actual)

        if not os.path.exists(folder):
            continue

        for filename in os.listdir(folder):

            image_path = os.path.join(folder, filename)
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

            total += 1

            if predicted == actual:
                correct += 1

            print(
                filename,
                "| Actual:", actual,
                "| Predicted:", predicted
            )

    accuracy = (correct / total * 100) if total else 0

    print("Correct:", correct)
    print("Total:", total)
    print("Accuracy:", round(accuracy, 2), "%")

print("\nChanging Light Evaluation Completed!")
