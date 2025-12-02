import cv2
import mediapipe as mp
import numpy as np
import pickle
import os

ENC_FILE = "encodings.pickle"
IMG_DIR = "faces"
os.makedirs(IMG_DIR, exist_ok=True)

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=True, max_num_faces=1)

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

def load_encodings():
    if os.path.exists(ENC_FILE):
        return pickle.load(open(ENC_FILE, "rb"))
    return []

def save_encodings(data):
    pickle.dump(data, open(ENC_FILE, "wb"))

def main():
    name = input("Enter student name: ")
    roll = input("Enter roll number: ")

    cap = cv2.VideoCapture(0)
    print("Press SPACE to capture face.")

    while True:
        ret, frame = cap.read()
        cv2.imshow("Register Face", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # SPACE
            embedding = get_embedding(frame)
            if embedding is None:
                print("Face not detected, try again.")
                continue

            filename = f"{roll}_{name}.jpg"
            cv2.imwrite(os.path.join(IMG_DIR, filename), frame)

            data = load_encodings()
            data.append({"name": name, "roll": roll, "embed": embedding})
            save_encodings(data)

            print(f"{name} ({roll}) registered successfully.")
            break

        elif key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()