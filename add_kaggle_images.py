
import random
import hashlib
import shutil
from pathlib import Path

# Kaggle dataset location
SOURCE = Path(
    r"C:\Users\yoges\Downloads\archive\plantvillage dataset\color"
)

# LeafLens project location
PROJECT = Path(
    r"C:\Users\yoges\OneDrive\Desktop\Leaflens"
)

DEST = PROJECT / "datasets" / "additional_100"

random.seed(42)

# Image extensions
EXTENSIONS = {".jpg", ".jpeg", ".png"}

def get_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Check source folder
healthy_folder = SOURCE / "Tomato___healthy"

if not healthy_folder.exists():
    print("ERROR: Tomato healthy folder not found!")
    raise SystemExit

# Collect existing image hashes to avoid exact duplicates
existing_hashes = set()

for folder_name in ["raw", "test_changing_light"]:
    folder = PROJECT / "datasets" / folder_name

    if folder.exists():
        for image in folder.rglob("*"):
            if image.suffix.lower() in EXTENSIONS:
                existing_hashes.add(get_hash(image))

print("Existing images checked:", len(existing_hashes))

# Collect healthy images
healthy_images = []

for image in healthy_folder.rglob("*"):
    if image.suffix.lower() in EXTENSIONS:
        if get_hash(image) not in existing_hashes:
            healthy_images.append(image)

# Collect diseased tomato images
diseased_images = []

for folder in SOURCE.iterdir():
    if folder.is_dir() and folder.name.startswith("Tomato___"):
        if folder.name != "Tomato___healthy":
            for image in folder.rglob("*"):
                if image.suffix.lower() in EXTENSIONS:
                    if get_hash(image) not in existing_hashes:
                        diseased_images.append(image)

# Check whether enough images are available
print("Available healthy:", len(healthy_images))
print("Available diseased:", len(diseased_images))

if len(healthy_images) < 50 or len(diseased_images) < 50:
    print("ERROR: Not enough unique images available.")
    raise SystemExit

# Do not overwrite an earlier selection
if DEST.exists():
    print("ERROR: additional_100 already exists.")
    print("Rename or inspect that folder before running again.")
    raise SystemExit

# Select 50 + 50
selected_healthy = random.sample(healthy_images, 50)
selected_diseased = random.sample(diseased_images, 50)

# Create folders
healthy_dest = DEST / "healthy"
diseased_dest = DEST / "diseased"

healthy_dest.mkdir(parents=True)
diseased_dest.mkdir(parents=True)

# Copy images without modifying originals
for i, image in enumerate(selected_healthy, 1):
    shutil.copy2(image, healthy_dest / f"healthy_{i:03d}{image.suffix.lower()}")

for i, image in enumerate(selected_diseased, 1):
    shutil.copy2(image, diseased_dest / f"diseased_{i:03d}{image.suffix.lower()}")

print("\n100 IMAGES COPIED SUCCESSFULLY!")
print("Healthy:", len(list(healthy_dest.iterdir())))
print("Diseased:", len(list(diseased_dest.iterdir())))
print("Total:", 100)
print("Saved location:", DEST)
