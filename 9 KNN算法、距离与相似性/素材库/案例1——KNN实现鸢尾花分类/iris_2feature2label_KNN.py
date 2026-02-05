# -*- coding: utf-8 -*-
"""
Created on Thu Jan 14 07:33:52 2021

@author: Zheng Zijie, Beijing National Day School
"""


#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from matplotlib.colors import ListedColormap
from sklearn import neighbors, datasets
from sklearn.metrics import classification_report

def load_datafromexcel(path): 
    #统一格式为：第0行为header行，第0列为index列，最后一列是label
    Sample_excel = pd.read_csv(path, header = 0, index_col = 0)
    Sample = Sample_excel.values  #转成numpy数组
    y = Sample[:,Sample.shape[1]-1]
    #print(y)
    X = Sample[:,0:Sample.shape[1]-1]
    #print(X)
    return X,y

def draw_figure(X,y,clf, save_paths=None): #画图函数
    h = .02  # step size in the mesh
    # Create color maps
    cmap_light = ListedColormap(['orange', 'cyan', 'cornflowerblue'])
    cmap_bold = ListedColormap(['darkorange', 'c', 'darkblue'])
    # Draw mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    y_predict=clf.predict(np.c_[xx.ravel(), yy.ravel()])    
    #Put the result into a color plot
    y_predict = y_predict.reshape(xx.shape)
    
    if save_paths:
        plt.figure(1, figsize=(10, 6))
        plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolor='k', s=20)
        plt.title("KNN Training Data")
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_paths[0], dpi=300, bbox_inches='tight')
        print(f"已保存: {save_paths[0]}")
        plt.close()
        
        plt.figure(2, figsize=(10, 6))
        plt.pcolormesh(xx, yy, y_predict, cmap=cmap_light)
        # Plot also the training points
        plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolor='k', s=20)
        plt.xlim(xx.min(), xx.max())
        plt.ylim(yy.min(), yy.max())
        plt.title("KNN with 2 features, Iris")
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_paths[1], dpi=300, bbox_inches='tight')
        print(f"已保存: {save_paths[1]}")
        plt.close()
    # plt.show()  # 如果需要显示图形，取消注释此行
    return

if __name__ == '__main__':
     #读取训练集数据
    X_train, y_train = load_datafromexcel(path = 'iris_2feature2label_train.csv') 
    X_train = X_train[:,:2]
    #读取测试数据
    X_test, y_test = load_datafromexcel(path = 'iris_2feature2label_test.csv') 
    X_test = X_test[:,:2]
    #训练模型
    n_neighbors = 5 #取K = 5，进行KNN
    clf =  neighbors.KNeighborsClassifier(n_neighbors) #使用KNN
    clf.fit(X_train,y_train) #不管算法怎么执行的，直接进行模型建立
    
    # training set的拟合准确率
    y_predict_train = clf.predict(X_train)
    print(classification_report(y_train,y_predict_train))
    
    # testing set的拟合准确率
    y_predict_test = clf.predict(X_test)
    print(classification_report(y_test,y_predict_test))
    
    # 创建保存图片的目录
    os.makedirs('figures', exist_ok=True)
    
    draw_figure(X_train,y_train,clf, ['figures/iris_2feature2label_KNN_data.png', 'figures/iris_2feature2label_KNN_boundary.png']) #training set画图
    #draw_figure(X_test,y_test,clf) #testing set画图    






