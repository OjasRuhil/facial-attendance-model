import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import pandas as pd
from datetime import datetime, date

ENC_FILE = "encodings.pickle"
ATT_FILE = "attendance.xlsx"

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1)

def get_embedding(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None
    lm = result.multi_face_landmarks[0].landmark
    coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    coords -= coords.mean(axis=0)
    coords /= coords.std(axis=0) + 1e-8
    return coords.flatten()

def mark_attendance(roll, name):
    today = date.today().isoformat()
    time_now = datetime.now().strftime("%H:%M:%S")

    if os.path.exists(ATT_FILE):
        df = pd.read_excel(ATT_FILE)
    else:
        df = pd.DataFrame(columns=["Roll", "Name", "Time", "Date"])

    if ((df["Roll"] == roll) & (df["Date"] == today)).any():
        return

    df.loc[len(df)] = [roll, name, time_now, today]
    df.to_excel(ATT_FILE, index=False)
    print(f"Attendance marked for {name} ({roll}) at {time_now}")

def main():
    if not os.path.exists(ENC_FILE):
        print("No registered faces found!")
        return

    data = pickle.load(open(ENC_FILE, "rb"))
    known_embs = np.array([d["embed"] for d in data])
    known_names = [d["name"] for d in data]
    known_rolls = [d["roll"] for d in data]

    cap = cv2.VideoCapture(0)
    print("Press Q to quit attendance system.")

    while True:
        ret, frame = cap.read()
        emb = get_embedding(frame)

        if emb is not None:
            distances = np.linalg.norm(known_embs - emb, axis=1)
            idx = np.argmin(distances)

            if distances[idx] < 1.0:
                name = known_names[idx]
                roll = known_rolls[idx]
                mark_attendance(roll, name)
                cv2.putText(frame, f"{name} ({roll})", (20,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)
            else:
                cv2.putText(frame, "Unknown", (20,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

        cv2.imshow("Attendance System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()