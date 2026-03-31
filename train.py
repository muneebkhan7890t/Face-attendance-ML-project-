import face_recognition
import cv2
import os
import numpy as np
import pickle
from sklearn import svm
from sklearn.preprocessing import LabelEncoder
from collections import Counter

# Path to dataset
dataset_path = "dataset"

X = []  # Face embeddings
y = []  # Labels (names)

print("📂 Loading dataset...")

# Loop through each person
for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)

    # Skip files, only process folders
    if not os.path.isdir(person_folder):
        continue

    count = 0
    for img_file in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_file)

        # Skip non-image files
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        img = face_recognition.load_image_file(img_path)

        # Use HOG model (faster) or CNN (more accurate if GPU available)
        encodings = face_recognition.face_encodings(img)

        if encodings:
            X.append(encodings[0])
            y.append(person_name)
            count += 1
        else:
            print(f"⚠️  No face found in {img_path}")

    print(f"✅ {person_name}: {count} images loaded")

# ── Validation ──────────────────────────────────────────────────────────────
if len(X) == 0:
    print("❌ No face data found! Check your dataset folder.")
    exit()

label_counts = Counter(y)
print(f"\n📊 Dataset summary: {dict(label_counts)}")

# Warn if classes are very imbalanced
min_count = min(label_counts.values())
max_count = max(label_counts.values())
if max_count > min_count * 2:
    print(f"⚠️  WARNING: Imbalanced dataset! Classes range from {min_count} to {max_count} images.")
    print("   Add more images for the smaller class for better accuracy.\n")

if min_count < 5:
    print(f"⚠️  WARNING: Some classes have fewer than 5 images. Add at least 10-20 images per person.\n")

# ── Train SVM ────────────────────────────────────────────────────────────────
X = np.array(X)
y = np.array(y)

# class_weight='balanced' fixes bias when one person has more images than another
clf = svm.SVC(
    kernel='rbf',
    gamma='scale',
    probability=True,
    class_weight='balanced',   # ← KEY FIX: prevents bias toward one person
    C=10.0
)
clf.fit(X, y)

# Save model along with class names for reference
model_data = {
    "classifier": clf,
    "classes": list(clf.classes_)
}

with open("svm_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

print(f"✅ Model trained! Classes learned: {list(clf.classes_)}")
print("💾 Saved as svm_model.pkl")
