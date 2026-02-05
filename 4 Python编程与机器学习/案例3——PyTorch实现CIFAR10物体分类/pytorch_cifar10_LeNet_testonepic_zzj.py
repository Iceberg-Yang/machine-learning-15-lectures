# -*- coding: utf-8 -*-
"""
Created on Mon Feb  7 10:04:25 2022

@author: zzj
"""

# -*- coding: utf-8 -*-
"""
Created on Sun Feb  6 23:04:13 2022

@author: zzj
"""

import torch
import torch_musa
import torchvision
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as Data
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import time
import os
import cv2
from torchsummary import summary



# ----------------------------------------------------------------------------------------------------------------------
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()    # super标准写法，不需要过度纠结
        self.conv = nn.Sequential(       # padding=2保证输入输出尺寸相同(参数依次是:输入深度，输出深度，ksize，步长，填充)
            nn.Conv2d(3, 6, 5),
            nn.ReLU(True), #激活函数是Relu
            nn.MaxPool2d(2, 2), #最大池化
            nn.Conv2d(6, 16, 5),
            nn.ReLU(True), #激活函数是Relu
            nn.MaxPool2d(2, 2)) #最大池化
        self.fc = nn.Sequential(
            nn.Linear(400, 120), 
            nn.Linear(120, 84), 
            nn.Linear(84, 10))
    def forward(self, x):
        out = self.conv(x) #卷积层
        out = out.view(out.size(0), -1)  #展平层
        out = self.fc(out) #全连接层
        return out


if __name__ == '__main__':
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    model_path = 'LeNet.pth'
    img_path = 'my_pic.png'
    # 检测设备：优先使用 MUSA（摩尔线程），然后是 CUDA，最后是 CPU
    if hasattr(torch, 'musa') and torch.musa.is_available():
        device = torch.device("musa:0")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    
    model = Net()
    # 加载模型时指定 map_location，将模型映射到当前设备
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (32, 32))
    trans = transforms.Compose(
    [
      transforms.ToTensor(),
      transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])
    img = trans(img)
    img = img.unsqueeze(0)
    #print(img.size())
    img = img.to(device)
    output = model(img)
    prob = F.softmax(output,dim=1) #prob是10个分类的概率
    #print(prob) #打印各类的概率
    value, predicted = torch.max(output.data, 1)  #选取最有可能类
    pred_class = classes[predicted.item()]
    print("The item is a "+pred_class+".") #打印最有可能的类