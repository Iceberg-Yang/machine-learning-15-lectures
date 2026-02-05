# -*- coding: utf-8 -*-
"""
Created on Sun Jan 30 11:05:57 2022

@author: zzj
"""


import numpy as np
import pickle
import imageio
import os

#将cifar10数据转化为图片+标签格式

#按照官网给出的标准方法读取文件
def unpickle(file):
    fo = open(file, 'rb')
    dict = pickle.load(fo,encoding='bytes') #以二进制的方式加载
    fo.close()
    return dict

#转换train数据集
for j in range(1, 6):
    dataName = os.path.join("dataset", "data_batch_" + str(j))
    Xtr = unpickle(dataName)
    print (dataName + " is loading...")
    for i in range(0, 10000):
        img = np.reshape(Xtr[b'data'][i], (3, 32, 32))
        img = img.transpose(1, 2, 0)
        # 创建输出目录
        output_dir = os.path.join('image_train', str(Xtr[b'labels'][i]))
        os.makedirs(output_dir, exist_ok=True)
        picName = os.path.join(output_dir, str(i + (j - 1)*10000) + '.jpg')
        imageio.imwrite(picName, img)
    print(dataName + " loaded.")
 
print ("test_batch is loading...")

#转换test数据集
testXtr = unpickle(os.path.join("dataset", "test_batch"))
# 创建测试集输出目录
os.makedirs('image_test', exist_ok=True)
for i in range(0, 10000):
    img = np.reshape(testXtr[b'data'][i], (3, 32, 32))
    img = img.transpose(1, 2, 0)
    picName = os.path.join('image_test', str(testXtr[b'labels'][i]) + '_' + str(i) + '.jpg')
    imageio.imwrite(picName, img)
print ("test_batch loaded.")

