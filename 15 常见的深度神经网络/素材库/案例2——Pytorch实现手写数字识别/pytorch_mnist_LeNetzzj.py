# -*- coding: utf-8 -*-
"""
Created on Fri Dec 24 16:33:06 2021

@author: 郑子杰
"""

import os
import gzip #用于读取mnist的标准文件
import numpy as np
import torch
import torch_musa
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision import datasets


#---------定义一个LeNet神经网络结构-------------#
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()    # super标准写法，不需要过度纠结
        self.conv = nn.Sequential(       # padding=2保证输入输出尺寸相同(参数依次是:输入深度，输出深度，ksize，步长，填充)
            nn.Conv2d(1, 6, 5, stride=1, padding=2),
            nn.ReLU(True), #激活函数是Relu
            nn.MaxPool2d(2, 2), #最大池化
            nn.Conv2d(6, 16, 5, stride=1, padding=0),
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

#---------使用函数从本地调用Mnist数据集---------#
class DealDataset(Dataset): #从本地调用MNIST数据
    def __init__(self, folder, data_name, label_name, transform=None):
        (train_set, train_labels) = self.load_data(folder, data_name, label_name) # 其实也可以直接使用torch.load(),读取之后的结果为torch.Tensor形式
        self.train_set = train_set
        self.train_labels = train_labels
        self.transform = transform

    def __getitem__(self, index):

        img, target = self.train_set[index], int(self.train_labels[index])
        if self.transform is not None:
            img = self.transform(img)
        return img, target

    def __len__(self):
        return len(self.train_set)
    
    def load_data(self,data_folder, data_name, label_name):
        with gzip.open(os.path.join(data_folder,label_name), 'rb') as lbpath: # rb表示的是读取二进制数据
            y_train = np.frombuffer(lbpath.read(), np.uint8, offset=8)
    
        with gzip.open(os.path.join(data_folder,data_name), 'rb') as imgpath:
            x_train = np.frombuffer(
                imgpath.read(), np.uint8, offset=16).reshape(len(y_train), 28, 28)
        return (x_train, y_train)

#-------训练一次模型时需要调用的函数-------------#
def train(model, train_Dataset, train_loader, optimizer, criterion, epoch, device):        
    model.train()  # 确保模型处于训练模式
    running_loss = 0.0
    running_acc = 0.0
    for i, data in enumerate(train_loader, 1):
        img, label = data
        # 将数据移动到设备（MUSA/CPU）
        img = img.to(device)
        label = label.to(device)
        # 向前传播
        out = model(img)
        loss = criterion(out, label)
        running_loss += loss.item() * label.size(0)
        _, pred = torch.max(out, 1)
        num_correct = (pred == label).sum()
        accuracy = (pred == label).float().mean()
        running_acc += num_correct.item()
        # 向后传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print('Train Loss: {:.6f}, Train Accuracy: {:.6f}'.format(
         running_loss / (len(train_Dataset)), running_acc / (len(train_Dataset))))

#---------测试一次需要调用的函数------------#
def test(model, test_Dataset, test_loader, criterion, epoch, device):
    model.eval()
    eval_loss = 0
    eval_acc = 0
    with torch.no_grad():
        for data in test_loader:
            img, label = data
            # 将数据移动到设备（MUSA/CPU）
            img = img.to(device)
            label = label.to(device)
            out = model(img)
            loss = criterion(out, label)
            eval_loss += loss.item() * label.size(0)
            _, pred = torch.max(out, 1)
            num_correct = (pred == label).sum()
            eval_acc += num_correct.item()
    print('Test Loss: {:.6f}, Test Accuracy: {:.6f}'.format(eval_loss / (len(test_Dataset)), eval_acc / (len(test_Dataset))))   

#---------主函数-----------#
if __name__ == '__main__':
    #定义参数
    batch_size = 128        # 批的大小
    learning_rate = 1e-2    # 学习率
    num_epoches = 10        # 遍历训练集的次数
   
    
    #从本地读取数据
    train_Dataset = DealDataset('./data/MNIST/raw', "train-images-idx3-ubyte.gz","train-labels-idx1-ubyte.gz",transform=transforms.ToTensor())
    test_Dataset = DealDataset('./data/MNIST/raw', "t10k-images-idx3-ubyte.gz","t10k-labels-idx1-ubyte.gz",transform=transforms.ToTensor())
    train_loader = DataLoader(train_Dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_Dataset, batch_size=batch_size, shuffle=False)
   
    #建立一个LeNet()模型
    model = LeNet()  # 图片大小是28x28,输入深度是1，最终输出的10类
   
    #检测并使用MUSA设备
    if hasattr(torch, 'musa') and torch.musa.is_available():
        device = torch.device("musa:0")
        print(f'使用设备: MUSA ({device})')
    else:
        device = torch.device("cpu")
        print(f'使用设备: CPU ({device})')
        print('警告: MUSA 不可用，使用 CPU 训练')
    
    model = model.to(device)
    print(f'模型参数设备: {next(model.parameters()).device}')
  
    # 定义loss和optimizer
    criterion = nn.CrossEntropyLoss() #定义损失函数为交叉熵（信息熵）
    optimizer = optim.SGD(model.parameters(), lr=learning_rate) #优化器使用SGD
    #训练和测试模型
    for epoch in range(num_epoches):
        print('#-------This is epoch {}---------#'.format(epoch + 1))      
        train(model, train_Dataset, train_loader, optimizer, criterion, epoch, device)
        test(model, test_Dataset, test_loader, criterion, epoch, device)
    print('Test finished')
    torch.save(model.state_dict(), 'LeNetzzj.pth')