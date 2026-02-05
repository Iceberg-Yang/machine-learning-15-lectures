# -*- coding: utf-8 -*-
"""
Created on Sat Aug 15 20:14:54 2020

@author: zzj
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.cluster import KMeans 

def load_datafromexcel(path): 
    #统一格式为：第0行为header行，第0列为index列，没有label
    Sample_excel = pd.read_csv(path, header = 0, index_col = 0)
    Sample = Sample_excel.values  #转成numpy数组
    X = Sample[:,0:Sample.shape[1]]
    return X

if __name__ == '__main__':
    # 创建保存图片的目录
    os.makedirs('figures', exist_ok=True)
    
    X = load_datafromexcel(path = '4class.csv')  #读取训练集数据
    plt.figure(1, figsize=(10, 6))
    plt.plot(X[:, 0], X[:, 1],'*')
    plt.title("Original Data")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/kmeans_4class_original_data.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/kmeans_4class_original_data.png")
    plt.close()
    ###分成四类
    plt.figure(2, figsize=(10, 6))
    clf = KMeans(n_clusters = 4).fit(X)
    y_predict = clf.predict(X)  #预测归的类
    for i in range(len(y_predict)):
        if y_predict[i] == 0:
            plt.plot(X[i, 0], X[i, 1],'*r')
        elif y_predict[i] == 1:
            plt.plot(X[i, 0], X[i, 1],'*b')
        elif y_predict[i] == 2:
            plt.plot(X[i, 0], X[i, 1],'*g')
        else: 
            plt.plot(X[i, 0], X[i, 1],'*m')
    print(clf.cluster_centers_)
    plt.plot(clf.cluster_centers_[:,0],clf.cluster_centers_[:,1],'^k', markersize=10, label='Cluster Centers') #绘制类别的中心位置
    plt.title("4 class K-means")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/kmeans_4class_clustering.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/kmeans_4class_clustering.png")
    plt.close()
    
    ##分成两类
    plt.figure(3, figsize=(10, 6))
    clf2 = KMeans(n_clusters =2).fit(X)
    y_predict2 = clf2.predict(X)  #预测归的类
    for i in range(len(y_predict2)):
        if y_predict2[i] == 0:
            plt.plot(X[i, 0], X[i, 1],'*r')
        else: 
            plt.plot(X[i, 0], X[i, 1],'*b')
    print(clf2.cluster_centers_)
    plt.plot(clf2.cluster_centers_[:,0],clf2.cluster_centers_[:,1],'^k', markersize=10, label='Cluster Centers') #绘制类别的中心位置
    plt.title("2 class K-means")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/kmeans_4class_2clusters.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/kmeans_4class_2clusters.png")
    plt.close()
    print("\n所有图形已保存到 figures/ 目录")
    # plt.show()  # 如果需要显示图形，取消注释此行
        
    
