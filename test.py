import cv2
import os
import numpy as np
from tensorflow.keras.models import load_model

def extract_test_frames(video_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    cap = cv2.VideoCapture(video_path)
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (128, 128))
        cv2.imwrite(os.path.join(output_folder, f"frame_{count}.jpg"), frame)
        count += 1
    cap.release()

def predict_video():
    extract_test_frames("videos/test_video.avi", "test_frames")
    
    model = load_model("model/heart_model.h5")

    normal, abnormal = 0, 0
    for fname in os.listdir("test_frames"):
        img = cv2.imread(os.path.join("test_frames", fname))
        img = cv2.resize(img, (128, 128))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
        pred = model.predict(img)[0][0]
        if pred > 0.5:
            normal += 1
        else:
            abnormal += 1

    print(f"🧪 Frames predicted as Normal: {normal}")
    print(f"🧪 Frames predicted as Abnormal: {abnormal}")

    if normal > abnormal:
        print("✅ Final Prediction: Normal Heart Motion")
    else:
        print("❌ Final Prediction: Abnormal Heart Motion")

predict_video()
