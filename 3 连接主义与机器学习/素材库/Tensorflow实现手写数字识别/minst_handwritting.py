# -*- coding: utf-8 -*-
"""
Created on Tue Aug 18 08:17:49 2020

@author: Zheng Zijie
"""

import os
import struct
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf


# os是python用于读取文件的库
# struct.unpack是读取2进制文件的一种方式（尤其是带有格式头），可以参考https://blog.csdn.net/jackyzhousales/article/details/78030847
# numpy用于处理数组
# matplotlib是python的数据绘图包https://www.jianshu.com/p/da385a35f68d
# tensorflow是机器学习框架，其中的keras库集成了许多机器学习的算法，其中大家用的最多的是神经网络

def load_mnist(path, kind):   #读取MNIST用的函数，知识标准的mnist库的调用方法
    labels_path = os.path.join(path,'%s-labels.idx1-ubyte'%kind)
    images_path = os.path.join(path,'%s-images.idx3-ubyte'%kind)
    with open(labels_path, 'rb') as lbpath:   #使用with open的做法，可以不必调用f.close()
        magic, n = struct.unpack('>II', lbpath.read(8))   #对于unpack的用法，不要过于纠结
        labels = np.fromfile(lbpath, dtype=np.uint8)  #8位无符号整型
    with open(images_path, 'rb') as imgpath:   
        magic, num, rows, cols = struct.unpack('>IIII', imgpath.read(16))  #不要过于纠结
        images = np.fromfile(imgpath, dtype=np.uint8).reshape(len(labels), 784)   #不要过于纠结
    return images, labels

def create_model(): #训练一个神经网络
    model = tf.keras.Sequential() #开始生成一个神经网路
    model.add(tf.keras.layers.Flatten(input_shape = (28, 28))) #这是一个纯展平操作，把28*28的数据展评成784*1的数据
    model.add(tf.keras.layers.Dense(128, activation = 'relu')) #128个神经元的全连接神经网络，激活函数是relu函数
    model.add(tf.keras.layers.Dropout(0.2)) #添加一个Dropout防止过拟合
    model.add(tf.keras.layers.Dense(10, activation='softmax'))
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy', metrics=['accuracy']) #编译模型
    return model


if __name__ == '__main__':
    X_train, y_train = load_mnist(path = 'dataset', kind = 'train') # 读取训练数据
    X_train = X_train.reshape(X_train.shape[0],28,28) #这里纯粹是为了演示方便，把一维向量拉成二维，事实上数据最好是展平的
    X_train = X_train/255.0
    X_test, y_test = load_mnist(path = 'dataset', kind = 't10k') # 读取测试数据   
    X_test = X_test.reshape(X_test.shape[0],28,28)
    X_test = X_test/255.0
    
    model = create_model()
    model.fit(X_train, y_train, epochs = 5, batch_size = 32) #这里的epoch是每个样本训练几轮，batch_size规定每一次做梯度下降选择的样本数，
    model.evaluate(X_test, y_test)  #对于测试数据集的准确性进行评估        
    model.save('model.keras') #存储模型
