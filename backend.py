import os
import shutil
from PIL import Image
import numpy as np
import cv2
import dlib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dlib models
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
detector = dlib.get_frontal_face_detector()

def convert_images_to_bmp(folder_path):
    for root, _, files in os.walk(folder_path):
        for filename in files:
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, filename)
                with Image.open(img_path) as img:
                    bmp_path = os.path.splitext(img_path)[0] + '.bmp'
                    img.save(bmp_path)
                os.remove(img_path)

def extract_features_from_folder(database_path):
    all_features = []
    image_paths = []
    
    for folder in os.listdir(database_path):
        folder_path = os.path.join(database_path, folder)
        if not os.path.isdir(folder_path):
            continue
        for filename in os.listdir(folder_path):
            if filename.endswith(".bmp"):
                img_path = os.path.join(folder_path, filename)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                gray = cv2.equalizeHist(gray)
                faces = detector(gray)
                if not faces:
                    continue
                
                landmarks = predictor(gray, faces[0])
                
                try:
                    feature = extract_features(landmarks)
                    all_features.append(feature)
                    image_paths.append(img_path)
                except:
                    print(f"Failed to extract features from {img_path}")
                    continue
                    
    return np.array(all_features), image_paths

def extract_features(landmarks):
    # Use your custom feature extraction logic
    x28, x29 = landmarks.part(42).x, landmarks.part(45).x
    x4, x6 = landmarks.part(24).x, landmarks.part(26).x
    x17, x18 = landmarks.part(50).x, landmarks.part(52).x
    x20, x21 = landmarks.part(58).x, landmarks.part(56).x
    x30, x31 = landmarks.part(15).x, landmarks.part(2).x
    
    feature1 = abs((x28 - x29) / (x4 - x6))
    feature2 = abs((x17 - x18) / (x20 - x21))
    feature3 = abs((x30 - x31) / (x17 - x18))
    feature4 = abs((landmarks.part(32).x - landmarks.part(36).x) / (landmarks.part(3).x - landmarks.part(15).x))
    feature5 = abs((landmarks.part(18).x - landmarks.part(27).y) / (landmarks.part(37).x - landmarks.part(46).x))
    feature6 = abs((landmarks.part(3).x - landmarks.part(15).x) / (landmarks.part(28).y - landmarks.part(9).y))
    feature7 = abs((landmarks.part(27).y - landmarks.part(46).y) / (landmarks.part(46).x - landmarks.part(17).y))
    
    return [feature1, feature2, feature3, feature4, feature5, feature6, feature7]

def cluster_and_organize(features, image_paths, output_path, num_clusters=3):
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    labels = kmeans.fit_predict(features_scaled)
    
    for i, img_path in enumerate(image_paths):
        cluster_id = labels[i]
        cluster_folder = os.path.join(output_path, f"cluster_{cluster_id}")
        os.makedirs(cluster_folder, exist_ok=True)
        shutil.copy(img_path, os.path.join(cluster_folder, os.path.basename(img_path)))

    print(f"Images organized into {num_clusters} clusters in: {output_path}")
