import face_recognition  # type: ignore
import cv2
import numpy as np
import csv
import os
import sys
from datetime import datetime
import time

# === Setup Directories ===
try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except Exception as e:
    print(f"Error setting working directory: {e}")
    sys.exit(1)

# === Webcam Init ===
video_capture = cv2.VideoCapture(0)
if not video_capture.isOpened():
    print("Cannot access the webcam.")
    print("👉 On macOS, go to: System Settings > Privacy & Security > Camera > Allow access to Terminal.")
    sys.exit(1)

# === Load Known Faces ===
def load_encoding(image_path, label):
    try:
        image = face_recognition.load_image_file(image_path)
        encoding_list = face_recognition.face_encodings(image)
        if encoding_list:
            return encoding_list[0]
        else:
            raise ValueError("No faces found in the image.")
    except Exception as e:
        print(f"Error loading {label}'s image ({image_path}): {e}")
        return None

known_faces_info = [
    ("RAJESH", "Faces/WhatsAppImage2025-06-27at17.35.24.jpeg"),
]

known_face_encodings = []
known_face_names = []

for name, path in known_faces_info:
    encoding = load_encoding(path, name)
    if encoding is not None:
        known_face_encodings.append(encoding)
        known_face_names.append(name)

if len(known_face_encodings) == 0:
    print("❌ No valid face encodings loaded. Exiting.")
    video_capture.release()
    sys.exit(1)

Students = known_face_names.copy()

# === Prepare Output Folders ===
output_folder = "AttendanceLogs"
unknown_folder = "UnknownFaces"
os.makedirs(output_folder, exist_ok=True)
os.makedirs(unknown_folder, exist_ok=True)

# === Attendance CSV File ===
now = datetime.now()
csv_filename = now.strftime("%d-%m-%Y_%H-%M-%S") + ".csv"
csv_path = os.path.join(output_folder, csv_filename)

# === Beep Function (macOS) ===
def beep():
    os.system("afplay /System/Library/Sounds/Glass.aiff")

# === Webcam Loop ===
with open(csv_path, "w", newline="") as f:
    csv_writer = csv.writer(f)
    csv_writer.writerow(["Name", "Time"])

    print("📷 Press 'q' to quit the camera window.")
    prev_time = time.time()

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break

        # === FPS Timer ===
        new_time = time.time()
        fps = 1 / (new_time - prev_time)
        prev_time = new_time

        # === Resize + Convert Frame ===
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)

            name = "Unknown"
            if matches[best_match_index]:
                name = known_face_names[best_match_index]

            # === Draw Face Box ===
            top, right, bottom, left = [v * 4 for v in face_location]
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, f"{name} PRESENT", (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

            # === Mark Attendance ===
            if name in Students:
                Students.remove(name)
                timestamp = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
                csv_writer.writerow([name, timestamp])
                print(f"✔️ Marked {name} present at {timestamp}")
                beep()

            # === Save Unknown Faces ===
            if name == "Unknown":
                unknown_face = frame[top:bottom, left:right]
                filename = datetime.now().strftime("%H-%M-%S") + ".jpg"
                filepath = os.path.join(unknown_folder, filename)
                cv2.imwrite(filepath, unknown_face)

        # === Show FPS on Screen ===
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # === Show Frame ===
        cv2.imshow("ATTENDANCE - Press 'q' to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Exiting...")
            break

video_capture.release()
cv2.destroyAllWindows()
