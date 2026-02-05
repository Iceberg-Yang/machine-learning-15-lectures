# -*- coding: utf-8 -*-
"""
Created on Sat Aug 15 20:14:54 2020

@author: zzj
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn import metrics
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
    
    X = load_datafromexcel(path = '2class.csv')  #读取训练集数据
    plt.figure(1, figsize=(10, 6))
    plt.plot(X[:, 0], X[:, 1],'*')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('KMeans 2-class: Original Data')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/kmeans_2class_original.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/kmeans_2class_original.png")
    plt.close()
    
    plt.figure(2, figsize=(10, 6))
    plt.plot(X[0:20, 0], X[0:20, 1],'*g', label='Class 1')
    plt.plot(X[21:40, 0], X[21:40, 1],'^k', label='Class 2')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('KMeans 2-class: Labeled Data')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/kmeans_2class_labeled.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/kmeans_2class_labeled.png")
    plt.close()
    # plt.show()  # 如果需要显示图形，取消注释此行