# -*- coding: utf-8 -*-
"""
Created on Thu Aug  5 20:48:35 2021

@author: NING MEI
"""


import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy import signal

# 创建保存图片的目录
os.makedirs('figures', exist_ok=True)

dirpath = "tsinghua.jpg" #读取图片
img_cv   = cv2.imread(dirpath) 
plt.figure(0) #画出原始图片
plt.imshow(img_cv) #画出原始图片
plt.axis('off')
plt.tight_layout()
plt.savefig('figures/tsinghua_original.png', dpi=300, bbox_inches='tight')
print("已保存: figures/tsinghua_original.png")
plt.close()
img_cv0  = img_cv[:,:,0] 
plt.figure(1)
plt.imshow(img_cv0, cmap=plt.cm.binary) #打印灰度图
plt.axis('off')
plt.tight_layout()
plt.savefig('figures/tsinghua_grayscale.png', dpi=300, bbox_inches='tight')
print("已保存: figures/tsinghua_grayscale.png")
plt.close()
filter_2=np.array([[1,0,-1]]) #提取纵向边界
der_2=signal.convolve2d(img_cv0,filter_2,mode='same') #scipy中的signal自带卷积运算
plt.figure(2)
plt.imshow(der_2, cmap=plt.cm.binary) #打印灰度图
plt.axis('off')
plt.tight_layout()
plt.savefig('figures/tsinghua_vertical_edge.png', dpi=300, bbox_inches='tight')
print("已保存: figures/tsinghua_vertical_edge.png")
plt.close()

filter_3=filter_2.T #提取横向边界
der_3=signal.convolve2d(img_cv0,filter_3,mode='same')
plt.figure(3)
plt.imshow(der_3, cmap=plt.cm.binary) #打印灰度图
plt.axis('off')
plt.tight_layout()
plt.savefig('figures/tsinghua_horizontal_edge.png', dpi=300, bbox_inches='tight')
print("已保存: figures/tsinghua_horizontal_edge.png")
plt.close()


filter_4=np.array([[1/9,1/9,1/9],
                   [1/9,1/9,1/9],
                   [1/9,1/9,1/9]]) #模糊
der_4=signal.convolve2d(img_cv0,filter_4,mode='same')
plt.figure(4)
plt.imshow(der_4, cmap=plt.cm.binary) #打印灰度图
plt.axis('off')
plt.tight_layout()
plt.savefig('figures/tsinghua_blur.png', dpi=300, bbox_inches='tight')
print("已保存: figures/tsinghua_blur.png")
plt.close()

filter_5=np.array([[0,-1,0],
                   [-1,2,-1],
                   [0,-1,0]])-filter_4 #锐化
der_5=signal.convolve2d(img_cv0,filter_5,mode='same') 
plt.figure(5)
plt.imshow(der_5, cmap=plt.cm.binary) #打印灰度图
plt.axis('off')
plt.tight_layout()
plt.savefig('figures/tsinghua_sharpen.png', dpi=300, bbox_inches='tight')
print("已保存: figures/tsinghua_sharpen.png")
plt.close()
print("\n所有图形已保存到 figures/ 目录")
# plt.show()  # 如果需要显示图形，取消注释此行