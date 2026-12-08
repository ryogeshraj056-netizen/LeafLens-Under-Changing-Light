
import csv
import os

ROOT = r"C:\Users\yoges\OneDrive\Desktop\Leaflens"

# Confusion matrix values
models = {
    "Old Model": [2, 12, 7, 9],
    "Kaggle Model": [4, 10, 4, 12]
}

results = []

for name, values in models.items():

    hh, hd, dh, dd = values

    accuracy = (hh + dd) / (hh + hd + dh + dd) * 100

    healthy_precision = hh / (hh + dh) * 100
    healthy_recall = hh / (hh + hd) * 100

    diseased_precision = dd / (hd + dd) * 100
    diseased_recall = dd / (dh + dd) * 100

    healthy_f1 = (
        2 * healthy_precision * healthy_recall /
        (healthy_precision + healthy_recall)
    )

    diseased_f1 = (
        2 * diseased_precision * diseased_recall /
        (diseased_precision + diseased_recall)
    )

    macro_precision = (healthy_precision + diseased_precision) / 2
    macro_recall = (healthy_recall + diseased_recall) / 2
    macro_f1 = (healthy_f1 + diseased_f1) / 2

    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 1),
        "Precision": round(macro_precision, 1),
        "Recall": round(macro_recall, 1),
        "F1_Score": round(macro_f1, 1)
    })

# Save CSV
csv_path = os.path.join(ROOT, "model_performance.csv")

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Create SVG chart without external plotting libraries
width, height = 800, 440
base_y = 335
scale = 2.5

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<text x="400" y="35" text-anchor="middle" font-size="23" font-weight="bold">LeafLens Model Performance</text>'
]

# Y-axis and grid
for value in range(0, 101, 20):
    y = base_y - value * scale
    svg.append(
        f'<line x1="75" y1="{y}" x2="760" y2="{y}" stroke="#dddddd"/>'
    )
    svg.append(
        f'<text x="60" y="{y+5}" text-anchor="end" font-size="13">{value}</text>'
    )

metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]
centers = [160, 330, 500, 670]

for metric, center in zip(metrics, centers):

    for index, result in enumerate(results):

        value = result[metric]
        x = center - 42 + index * 48
        bar_height = value * scale
        y = base_y - bar_height

        color = "#4472C4" if index == 0 else "#ED7D31"

        svg.append(
            f'<rect x="{x}" y="{y}" width="36" height="{bar_height}" fill="{color}"/>'
        )

        svg.append(
            f'<text x="{x+18}" y="{y-7}" text-anchor="middle" font-size="12">{value}%</text>'
        )

    label = metric.replace("_", " ")
    svg.append(
        f'<text x="{center}" y="365" text-anchor="middle" font-size="14">{label}</text>'
    )

# Legend
svg.append('<rect x="260" y="395" width="16" height="16" fill="#4472C4"/>')
svg.append('<text x="282" y="408" font-size="13">Old Model</text>')
svg.append('<rect x="405" y="395" width="16" height="16" fill="#ED7D31"/>')
svg.append('<text x="427" y="408" font-size="13">Kaggle Model</text>')

svg.append('</svg>')

chart_path = os.path.join(ROOT, "model_performance.svg")

with open(chart_path, "w", encoding="utf-8") as f:
    f.write("\n".join(svg))

print("PERFORMANCE VISUALIZATION COMPLETED!")
print("\nModel Performance:")

for result in results:
    print(result)

print("\nCSV Saved:", csv_path)
print("Graph Saved:", chart_path)
