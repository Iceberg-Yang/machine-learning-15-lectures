# -*- coding: utf-8 -*-
"""
Created on Mon Aug 19 15:22:54 2024

@author: NING MEI
"""

import numpy as np
import torch
import torch_musa
from sklearn import datasets
import torch.nn.functional as F
import pandas as pd
# 数据准备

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
#data = data[:100,:2] #只保留前两类，只保留前两列
#labels = labels[:100] #只保留前两类，只保留前两列

data = torch.FloatTensor(data)
labels = torch.LongTensor(labels)

# 定义BP神经网络
class Net(torch.nn.Module):
    def __init__(self, n_feature, n_hidden, n_output):
        super(Net, self).__init__()
        self.fc1 = torch.nn.Linear(n_feature, n_hidden)
        #self.dropout = torch.nn.Dropout(0.1) #添加dropout层
        self.fc2 = torch.nn.Linear(n_hidden, n_output)

    def forward(self, x):
        x = self.fc1(x) 
        #x = self.dropout(x)
        x = F.softmax(self.fc2(x),dim = -1) #多分类，用softmax换掉sigmoid,在最后一个维度，即n_class上进行softmax
        return x

net = Net(n_feature=4, n_hidden=3, n_output=3)

# 定义损失函数和优化器
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)

# 训练网络
for epoch in range(100):
    # 前向传播
    out = net(data)
    # 计算损失
    loss = criterion(out, labels)
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 计算准确率
    _, predicted = torch.max(out, 1)
    correct = (predicted == labels).sum().item()
    accuracy = correct / labels.size(0)

    # 打印信息
    if (epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/100], Loss: {loss.item():.4f}, Accuracy: {accuracy:.4f}')


net_parameters = list(net.named_parameters())
print(net_parameters)

# 为了能够打印任意数据输入后各层的输出，我们需要创建一个函数，该函数接受数据点的位置索引（i）和神经网络实例作为参数。

def print_layer_outputs(net, data_point_index):
    # 选择数据点
    data_point = data[data_point_index]
    
    # 打印该数据点在每一层的输出
    with torch.no_grad():
        # 第一层的输出
        first_layer_output = F.sigmoid(net.fc1(data_point.unsqueeze(0)))
        # 整个网络的输出
        final_output = F.sigmoid(net.fc2(first_layer_output.unsqueeze(0)))
        
    return final_output

# 测试函数，打印第0个数据点的每一层输出
print("某单个数据输出如下：",print_layer_outputs(net, 64))

