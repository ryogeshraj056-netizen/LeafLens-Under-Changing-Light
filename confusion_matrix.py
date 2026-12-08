
import csv
from collections import defaultdict

ROOT = r"C:\Users\yoges\OneDrive\Desktop\Leaflens"
file_path = ROOT + r"\error_analysis.csv"

matrices = defaultdict(lambda: {
    "Healthy_Healthy": 0,
    "Healthy_Diseased": 0,
    "Diseased_Healthy": 0,
    "Diseased_Diseased": 0
})

with open(file_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        model = row["Model"]
        actual = row["Actual"]
        predicted = row["Predicted"]

        key = actual + "_" + predicted
        matrices[model][key] += 1

for model, matrix in matrices.items():

    print("\n==============================")
    print(model)
    print("==============================")

    print("                  Predicted")
    print("                 Healthy  Diseased")
    print(
        f"Actual Healthy     {matrix['Healthy_Healthy']:3}      "
        f"{matrix['Healthy_Diseased']:3}"
    )
    print(
        f"Actual Diseased    {matrix['Diseased_Healthy']:3}      "
        f"{matrix['Diseased_Diseased']:3}"
    )

    correct = matrix["Healthy_Healthy"] + matrix["Diseased_Diseased"]
    total = sum(matrix.values())

    accuracy = correct / total * 100 if total else 0

    print("\nCorrect:", correct)
    print("Total:", total)
    print(f"Accuracy: {accuracy:.1f}%")
