import cv2
import os
import numpy as np
from PIL import Image

# Paths
DATASET_PATH = 'dataset'
TRAINED_MODEL_PATH = 'face-trainer.yml'
HAAR_CASCADE_PATH = 'haarcascade_frontalface_default.xml'

# Create dataset folder if not exists
if not os.path.exists(DATASET_PATH):
    os.makedirs(DATASET_PATH)

def create_dataset():
    cam = cv2.VideoCapture(0)
    detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

    user_id = input("Enter your ID: ")
    sample_num = 0

    print("[INFO] Starting face capture. Look at the camera...")

    while True:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            sample_num += 1
            face_img = gray[y:y+h, x:x+w]
            file_path = f"{DATASET_PATH}/User.{user_id}.{sample_num}.jpg"
            cv2.imwrite(file_path, face_img)
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.imshow("Capturing Faces", img)

        if cv2.waitKey(100) & 0xFF == ord('q') or sample_num >= 20:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Face capture complete for ID {user_id}.")

def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    face_samples = []
    ids = []

    detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

    for image_path in image_paths:
        PIL_img = Image.open(image_path).convert('L')
        img_numpy = np.array(PIL_img, 'uint8')

        try:
            id = int(os.path.split(image_path)[-1].split(".")[1])
        except:
            continue

        faces = detector.detectMultiScale(img_numpy)
        for (x, y, w, h) in faces:
            face_samples.append(img_numpy[y:y+h, x:x+w])
            ids.append(id)

    return face_samples, ids

def train_model():
    print("\n[INFO] Training faces... Please wait.")
    faces, ids = get_images_and_labels(DATASET_PATH)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.save(TRAINED_MODEL_PATH)
    print("[INFO] Training complete and model saved.")

def recognize_faces():
    if not os.path.exists(TRAINED_MODEL_PATH):
        print("[ERROR] No trained model found. Train first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINED_MODEL_PATH)
    faceCascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

    # Replace this with your actual mapping
    names = ['USHA', 'PRAVIN']

    cam = cv2.VideoCapture(0)
    cam.set(3, 640)
    cam.set(4, 480)

    minW = 0.1 * cam.get(3)
    minH = 0.1 * cam.get(4)

    font = cv2.FONT_HERSHEY_SIMPLEX
    confidence_threshold = 70

    print("[INFO] Starting face recognition. Press 'q' to exit.")

    while True:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                              minSize=(int(minW), int(minH)))

        for (x, y, w, h) in faces:
            id, confidence = recognizer.predict(gray[y:y + h, x:x + w])

            if confidence < confidence_threshold:
                name = names[id] if 0 <= id < len(names) else "Unknown"
            else:
                name = "Unknown"

            label = f"{name} {round(100 - confidence)}%"
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(img, label, (x+5, y-5), font, 0.9, (255, 255, 255), 2)

        cv2.imshow('Face Recognition', img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        
    cam.release()
    cv2.destroyAllWindows()

# ------------------------
# CLI Menu
# ------------------------
if __name__ == "__main__":
    while True:
        print("\n--- Face Recognition System ---")
        print("1. Create Dataset")
        print("2. Train Model")
        print("3. Recognize Faces")
        print("4. Exit")

        choice = input("Enter your choice: ")

        if choice == '1':
            create_dataset()
        elif choice == '2':
            train_model()
        elif choice == '3':
            recognize_faces()
        elif choice == '4':
            break
        else:
            print("Invalid choice. Try again.")
