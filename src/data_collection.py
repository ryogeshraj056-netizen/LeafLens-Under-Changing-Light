
import os
import cv2
import numpy as np

DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "datasets",
    "raw"
)

categories = ["healthy", "diseased"]

X = []
y = []

for label, category in enumerate(categories):

    folder_path = os.path.join(
        DATASET_PATH,
        category
    )

    if not os.path.exists(folder_path):
        print("Folder not found:", folder_path)
        continue

    for image_name in os.listdir(folder_path):

        image_path = os.path.join(
            folder_path,
            image_name
        )

        image = cv2.imread(image_path)

        if image is None:
            print("Invalid image:", image_name)
            continue

        image = cv2.resize(image, (128, 128))

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        X.append(image)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Dataset loading completed!")
print("Total images:", len(X))
print("Image shape:", X.shape)
print("Labels:", y)

