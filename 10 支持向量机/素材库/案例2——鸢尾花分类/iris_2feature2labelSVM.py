# -*- coding: utf-8 -*-
"""
Created on Tue Aug 11 20:12:48 2020

@author: zzj
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from matplotlib.colors import ListedColormap
from sklearn import datasets
from sklearn import neighbors, linear_model 
from sklearn.neural_network import MLPClassifier  
from sklearn import svm #调用sklearn里面的svm函数
from sklearn.metrics import classification_report #调用sklearn里面的svm函数


def load_datafromexcel(path): 
    #统一格式为：第0行为header行，第0列为index列，最后一列是label
    Sample_excel = pd.read_csv(path, header = 0, index_col = 0)
    Sample = Sample_excel.values  #转成numpy数组
    y = Sample[:,Sample.shape[1]-1]
    #print(y)
    X = Sample[:,0:Sample.shape[1]-1]
    #print(X)
    return X,y

def draw_figure(X,y,clf, save_path=None): #画图函数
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
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(xx, yy, y_predict, cmap=cmap_light)
    # Plot also the training points
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolor='k', s=20)
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title("Iris 2 feature 2 label")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"已保存: {save_path}")
        plt.close()
    # plt.show()  # 如果需要显示图形，取消注释此行
    return

if __name__ == '__main__':
    X_train, y_train = load_datafromexcel(path = 'iris_2feature2label_train.csv')  #读取训练集数据
    X_train = X_train[:,:2]
    #测试集=训练集
    X_test, y_test = load_datafromexcel(path = 'iris_2feature2label_test.csv')  #读取训练集数据
    X_test = X_test[:,:2]
    #支持向量机训练模型
    clf = svm.SVC(C=10000000000, kernel = 'linear', tol = 1e-3)  #线性支持向量机
    #clf = svm.SVC(C=10000000000, kernel = 'rbf', tol = 1e-3)  #rbf核支持向量机
    clf.fit(X_train,y_train) #不管算法怎么执行的，直接进行模型建立
    
    # training set的拟合准确率
    y_predict_train = clf.predict(X_train)
    print(classification_report(y_train,y_predict_train))
    
    # testing set的拟合准确率
    y_predict_test = clf.predict(X_test)
    print(classification_report(y_test,y_predict_test))
    
    # 创建保存图片的目录
    os.makedirs('figures', exist_ok=True)
    
    draw_figure(X_train,y_train,clf, 'figures/iris_2feature2labelSVM_train.png') #train画图
    draw_figure(X_test,y_test,clf, 'figures/iris_2feature2labelSVM_test.png') #test画图
    
    
    
    
    
    #KNN训练模型
    # n_neighbors = 5 #取K = 5，进行KNN
    # clf =  neighbors.KNeighborsClassifier(n_neighbors) #使用KNN
    # clf.fit(X_train,y_train) #不管算法怎么执行的，直接进行模型建立
    # draw_figure(X_train,y_train,clf) #training set KNN 画图
    
    # Logistic 训练模型
    # clf =  linear_model.LogisticRegression(C=1e10) #使用Logistic回归模型进行拟合
    # clf.fit(X_train,y_train) #生成模型
    # draw_figure(X_train,y_train,clf) #training set KNN 画图
    
    # Neural Network训练模型
    # clf =  MLPClassifier(solver='lbfgs', alpha=1e-5, hidden_layer_sizes=(5), random_state=1) 
    # clf.fit(X_train,y_train) #不管算法怎么执行的，直接进行模型建立
    # draw_figure(X_train,y_train,clf) #使用训练集集进行画图验证

    
