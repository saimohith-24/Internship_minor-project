import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime
import time

# ----------------------- Load Images --------------------------
path = 'images'
student_files = os.listdir(path)

images = []
student_names = []

print("\n🔍 Loading images...")

for file in student_files:
    full_path = os.path.join(path, file)

    # Skip system files like .DS_Store
    if file.startswith('.'):
        print(f"⚠️ Skipped system file: {file}")
        continue

    img = cv2.imread(full_path)

    if img is None:
        print(f"❌ ERROR: Cannot read image: {file}")
        continue

    images.append(img)
    student_names.append(os.path.splitext(file)[0])
    print(f"✅ Loaded: {file}")

print("\n📌 Final student list:", student_names)

# ------------------ Generate Feature Vector -------------------
def get_feature_vector(img):
    try:
        img = cv2.resize(img, (100, 100))
    except:
        return None

    hist = cv2.calcHist(
        [img], [0, 1, 2], None,
        [8, 8, 8], [0, 256, 0, 256, 0, 256]
    )
    return cv2.normalize(hist, hist).flatten()

encoded_faces = []

print("\n🧠 Encoding faces...")

for img, name in zip(images, student_names):
    vec = get_feature_vector(img)
    if vec is None:
        print(f"❌ Could NOT encode: {name}")
        continue

    encoded_faces.append(vec)
    print(f"✅ Encoded: {name}")

# ---------------- Mediapipe Face Detection ---------------------
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# Store last attendance timestamps
last_seen = {}  # { "name": timestamp }

def mark_attendance(name):
    current_time = time.time()

    # Mark attendance only once every 60 seconds
    if name not in last_seen or current_time - last_seen[name] >= 60:
        with open("Attendance.csv", "a+") as file:
            now = datetime.now().strftime("%H:%M:%S")
            file.write(f"{name},{now}\n")

        print(f"🟢 Attendance marked for {name} at {datetime.now().strftime('%H:%M:%S')}")
        last_seen[name] = current_time

# ----------------------- Webcam Loop ---------------------------
print("\n🎥 Starting camera... (Press Q to quit)\n")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera error")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if results.detections:
        for det in results.detections:
            box = det.location_data.relative_bounding_box
            h, w, _ = frame.shape

            x1 = int(box.xmin * w)
            y1 = int(box.ymin * h)
            x2 = x1 + int(box.width * w)
            y2 = y1 + int(box.height * h)

            face = frame[y1:y2, x1:x2]

            if face.size != 0:
                vector = get_feature_vector(face)
                if vector is None:
                    continue

                distances = [np.linalg.norm(vector - enc) for enc in encoded_faces]
                idx = np.argmin(distances)

                if distances[idx] < 3:   # Matching threshold
                    name = student_names[idx]
                    mark_attendance(name)

                    # Draw rectangle + name
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, name, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
