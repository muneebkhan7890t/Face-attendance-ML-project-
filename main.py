import cv2
import face_recognition
import pickle
import pandas as pd
from datetime import datetime
import numpy as np
import os

# ── Load trained SVM model ───────────────────────────────────────────────────
with open("svm_model.pkl", "rb") as f:
    model_data = pickle.load(f)

clf = model_data["classifier"]
known_classes = model_data["classes"]
print(f"✅ Model loaded. Known persons: {known_classes}")

# ── Load student info ────────────────────────────────────────────────────────
students = pd.read_csv("students.csv")
# Normalize names to lowercase for safe comparison
students['name_lower'] = students['name'].str.lower().str.strip()

# ── Attendance file setup ────────────────────────────────────────────────────
ATTENDANCE_FILE = "attendance.csv"

def init_attendance_file():
    """Create attendance file with header if it doesn't exist."""
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w") as f:
            f.write("Name,Time\n")
        print(f"📄 Created {ATTENDANCE_FILE}")

def get_marked_names():
    """Return a set of names already marked today."""
    marked = set()
    try:
        df = pd.read_csv(ATTENDANCE_FILE)
        today = datetime.now().strftime("%Y-%m-%d")
        if not df.empty and 'Time' in df.columns:
            # Only check today's attendance
            today_df = df[df['Time'].str.startswith(today)]
            marked = set(today_df['Name'].str.lower().str.strip().tolist())
    except Exception:
        pass
    return marked

def mark_attendance(name):
    """Mark attendance for a person only once per day."""
    marked_today = get_marked_names()
    if name.lower().strip() not in marked_today:
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_FILE, "a") as f:
            f.write(f"{name},{time_str}\n")
        print(f"📝 Marked attendance: {name} at {time_str}")
        return True
    return False  # Already marked

# ── Confidence threshold ─────────────────────────────────────────────────────
# Raise this if you get false positives; lower if real faces are being missed
CONFIDENCE_THRESHOLD = 0.75  # 75% — stricter than your original 60%

# ── Camera setup ─────────────────────────────────────────────────────────────
init_attendance_file()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot open camera!")
    exit()

print("🎥 Camera started. Press ESC to quit.\n")

# Process every N frames (speeds up, reduces lag)
frame_count = 0
PROCESS_EVERY_N_FRAMES = 2

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read frame from camera.")
        break

    frame_count += 1

    # ── Skip frames for performance ──────────────────────────────────────────
    if frame_count % PROCESS_EVERY_N_FRAMES != 0:
        cv2.imshow("Face Recognition ML Attendance", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # ── Resize for faster processing ─────────────────────────────────────────
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb, model="hog")
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        encoding_array = np.array(face_encoding).reshape(1, -1)

        predicted_name = clf.predict(encoding_array)[0]
        probabilities = clf.predict_proba(encoding_array)[0]
        max_prob = probabilities.max()

        # Scale face_location back up (since we resized the frame to 50%)
        top, right, bottom, left = [v * 2 for v in face_location]

        if max_prob >= CONFIDENCE_THRESHOLD:
            # ── Known face ───────────────────────────────────────────────────
            name_lower = predicted_name.lower().strip()
            match = students[students['name_lower'] == name_lower]

            if not match.empty:
                student = match.iloc[0]
                label = (
                    f"{student['name']} | "
                    f"Roll: {student['roll_no']} | "
                    f"{student['department']} | "
                    f"Fee: {student['fee_status']}"
                )
                box_color = (0, 255, 0)   # Green for known
            else:
                # Face recognized but not in students.csv
                label = f"{predicted_name} (not in CSV)"
                box_color = (0, 165, 255)  # Orange

            mark_attendance(predicted_name)

        else:
            # ── Unknown face (low confidence) ────────────────────────────────
            label = f"Unknown ({max_prob:.0%})"
            box_color = (0, 0, 255)  # Red for unknown

        # ── Draw bounding box and label ───────────────────────────────────────
        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)

        # Background rectangle for text readability
        text_y = top - 10 if top - 10 > 10 else bottom + 20
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (left, text_y - text_h - 4), (left + text_w, text_y + 2), box_color, -1)
        cv2.putText(frame, label, (left, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    cv2.imshow("Face Recognition ML Attendance", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Camera closed.")
