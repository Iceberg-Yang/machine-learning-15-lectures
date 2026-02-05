# -*- coding: utf-8 -*-
"""
Created on Mon Aug 19 15:50:08 2024

@author: NING MEI

"""
import numpy as np
import pandas as pd

def load_datafromexcel(path): 
    #统一格式为：第0行为header行，第0列为index列，最后一列是label
    Sample_excel = pd.read_csv(path, header = 0, index_col = 0)
    Sample = Sample_excel.values  #转成numpy数组
    y = Sample[:,Sample.shape[1]-1]
    #print(y)
    X = Sample[:,0:Sample.shape[1]-1]
    #print(X)
    return X,y
data, labels = load_datafromexcel(path = 'iris.csv')  #读取鸢尾花数据
data = data[:100,:2] #只保留前两类，只保留前两列
labels = labels[:100] #只保留前两类，只保留前两列

def ForwardNeuralNetwork(x,x_index):
    x1 = x[x_index,0]
    x2 = x[x_index,1]
    y1 = 1.0532*x1+(-1.5640)*x2-0.7799 #
    y1 = 1/(1+np.exp(-y1))
    y2 = -0.8611*x1+(0.9990)*x2+1.3574 #
    y2 = 1/(1+np.exp(-y2))
    z1 = -1.8011*y1+1.0069*y2+0.5295 
    z1 = 1/(1+np.exp(-z1))
    z2 = 1.3088*y1+(-1.8841)*y2+0.1506
    z2 = 1/(1+np.exp(-z2))
    print(y1,y2,z1,z2)
    return z2
ForwardNeuralNetwork(data,0)



