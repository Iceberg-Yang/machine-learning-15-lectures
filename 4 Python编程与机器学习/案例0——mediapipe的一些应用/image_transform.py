# -*- coding: utf-8 -*-
"""
Created on Sat Jan 22 15:20:22 2022

@author: ZZJ

使用此程序可以将dir_path文件夹下的所有图片转成固定大小

"""

import cv2
import os
dir_path = 'background'  #这里填写文件夹绝对路径，注意：必须是绝对路径，可以将一个文件夹中的所有jpg图片都转成640*480大小
for root, subdirs, files in os.walk(dir_path):
   for f in files:
       if f.endswith('jpg'): #如果要转png图片的大小，就将这个改成.png
           # print(f)
           img = cv2.imread(dir_path + '\\' + f)
           img = cv2.resize(img, (640, 480)) #图片的大小640*480，也可以相应的改成别的
           cv2.imwrite(dir_path + '\\' + f, img)
           print(*["Image", f, "is resized to 640 X 480"])