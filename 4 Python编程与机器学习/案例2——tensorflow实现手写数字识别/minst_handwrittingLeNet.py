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
    model.add(tf.keras.layers.Conv2D(6,(5,5),activation='relu',padding='same',input_shape=(28,28,1))) #卷积层，第一个参数代表有6个卷积核，每个大小为*5
    model.add(tf.keras.layers.MaxPool2D((2,2))) #池化层，每2*2的范围内采用最大池化
    model.add(tf.keras.layers.Conv2D(16,(5,5),activation='relu')) #卷积层，16个卷积核，每个大小为5*5，激活函数选择relu
    model.add(tf.keras.layers.MaxPool2D((2,2))) #池化层，每2*2的范围内采用最大池化
    model.add(tf.keras.layers.Flatten()) #展平层，将矩阵转为向量（方便运算）
    model.add(tf.keras.layers.Dense(120,activation='relu')) #全连接第一层，激活函数选择relu，输出为一个120维的变量
    model.add(tf.keras.layers.Dense(84,activation='relu')) #输出第二层，激活函数选择relu，输出为一个84维的变量
    model.add(tf.keras.layers.Dense(10,activation='softmax')) #输出最后一层，激活函数选择softmax，用来识别到底是那个数字
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy', metrics=['accuracy']) #编译模型,优化算法选择adam，损失函数选择交叉熵，参数最后反馈识别准确率
    return model


if __name__ == '__main__':
    X_train, y_train = load_mnist(path = 'dataset', kind = 'train') # 读取训练数据
    X_train = X_train.reshape(X_train.shape[0],28,28,1) #这里纯粹是为了演示方便，把一维向量拉成二维，事实上数据最好是展平的
    X_train = X_train/255.0
    X_test, y_test = load_mnist(path = 'dataset', kind = 't10k') # 读取测试数据   
    X_test = X_test.reshape(X_test.shape[0],28,28,1)
    X_test = X_test/255.0
    
    model = create_model()
    model.fit(X_train, y_train, epochs = 5, batch_size = 32) #这里的epoch是每个样本训练几轮，batch_size规定每一次做梯度下降选择的样本数，
    model.evaluate(X_test, y_test)  #对于测试数据集的准确性进行评估    
    print(model.evaluate(X_test, y_test))    
    model.save('model.h5') #存储模型
