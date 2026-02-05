# -*- coding: utf-8 -*-
"""
Created on Sat Jan 22 14:09:02 2022
姿势检测

@author: zheng
"""

import cv2
import mediapipe as mp
#------------调用mediapipe--pose的模型用于姿势探索----------------#
mp_drawing = mp.solutions.drawing_utils 
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose

#------------使用CV2调用摄像头-------------------------------#
cap = cv2.VideoCapture(0) #调用电脑的摄像头
cap.set(3,640) #设定显示窗口长度为640*480
cap.set(4,480)
with mp_pose.Pose( #设定pose的基本参数
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as pose:
  while cap.isOpened():   
    success, image = cap.read()
    if not success:
      print("Ignoring empty camera frame.")
      continue

    # 初始化一张用于放在Opencv窗口的空白图
    image.flags.writeable = False
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image)

    # 在窗口中跟踪人的pose
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    mp_drawing.draw_landmarks(
        image,
        results.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
    # 打开窗口，绘图
    cv2.imshow('MediaPipe Pose', cv2.flip(image, 1))
    k = cv2.waitKey(5)#每5ms刷新一次，电脑比较好的可以设定成更小的整数值，否则需要设定成更大的整数值
    if cv2.getWindowProperty('MediaPipe Pose',cv2.WND_PROP_VISIBLE) < 1:        
        break 
    if k == 27:
        break
cap.release()
cv2.destroyAllWindows()