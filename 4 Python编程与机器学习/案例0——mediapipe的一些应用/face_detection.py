# -*- coding: utf-8 -*-
"""
Created on Sat Jan 22 08:29:45 2022
face detection
@author: zheng
参考：mediapipe官网https://google.github.io/mediapipe/solutions/face_detection
"""

import cv2
import mediapipe as mp
mp_face_detection = mp.solutions.face_detection  #调用mediapipe的face_detection的库
mp_drawing = mp.solutions.drawing_utils #调用mediapipe的患处面部探测点的库

cap = cv2.VideoCapture(0) #一般情况下，camera直接默认接的是0号通道
with mp_face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.5) as face_detection:
  while cap.isOpened():
    success, image = cap.read()
    if not success:
      print("Ignoring empty camera frame.")
      # If loading a video, use 'break' instead of 'continue'.
      continue

    image.flags.writeable = False 
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_detection.process(image)

    # Draw the face detection annotations on the image.
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if results.detections:
      for detection in results.detections:
        mp_drawing.draw_detection(image, detection)
    # Flip the image horizontally for a selfie-view display.
    cv2.imshow('MediaPipe Face Detection', cv2.flip(image, 1))
    k = cv2.waitKey(5)
    if cv2.getWindowProperty('MediaPipe Face Detection',cv2.WND_PROP_VISIBLE) < 1:        
        break 
    if k == 27:
        break
cap.release()
cv2.destroyAllWindows()