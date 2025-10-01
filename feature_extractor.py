# feature_extractor.py
import dlib
import numpy as np
import cv2

predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

def extract_features(gray, face, draw_on=None):
    landmarks = predictor(gray, face)

    # Optional: draw landmarks on the image
    if draw_on is not None:
        for i in range(68):
            x = landmarks.part(i).x
            y = landmarks.part(i).y
            cv2.circle(draw_on, (x, y), 2, (0, 255, 0), -1)

    try:
        # Custom feature logic from your code
        x28, y28 = landmarks.part(42).x, landmarks.part(42).y
        x29, y29 = landmarks.part(45).x, landmarks.part(45).y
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
    except:
        return None
