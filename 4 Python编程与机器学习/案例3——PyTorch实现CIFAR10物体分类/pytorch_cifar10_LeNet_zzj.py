# -*- coding: utf-8 -*-
"""
Created on Sun Feb  6 21:48:13 2022

@author: zzj
"""

# -*- coding: utf-8 -*-
"""
Created on Sun Feb  6 21:05:58 2022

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
from torchsummary import summary



#---------定义一个LeNet神经网络结构-------------#
#---------想要更改网络结构只需要修改class Net里的代码变成其他网络结构---------------#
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

# ----------------------------------------------------------------------------------------------------------------------

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict


# 从源文件读取数据
# 返回 train_data[50000,3072]和labels[50000]
#    test_data[10000,3072]和labels[10000]
def get_data(train=False):
    data = None
    labels = None
    if train == True:
        for i in range(1, 6):
            batch = unpickle(os.path.join('dataset', 'data_batch_' + str(i)))
            if i == 1:
                data = batch[b'data']
            else:
                data = np.concatenate([data, batch[b'data']])

            if i == 1:
                labels = batch[b'labels']
            else:
                labels = np.concatenate([labels, batch[b'labels']])
    else:
        batch = unpickle(os.path.join('dataset', 'test_batch'))
        data = batch[b'data']
        labels = batch[b'labels']
    return data, labels


# 将标签转换为torch.LongTensor
def target_transform(label):
    label = np.array(label)         # 变为ndarray
    target = torch.from_numpy(label).long()     # 变为torch.LongTensor
    return target


'''
自定义数据集读取框架来载入cifar10数据集
需要继承data.Dataset
'''

# 数据集
class Cifar10_Dataset(Data.Dataset):
    def __init__(self, train=True, transform=None, target_transform=None):
        # 初始化文件路径
        self.transform = transform
        self.target_transform = target_transform
        self.train = train
        # 载入训练数据集
        if self.train:
            self.train_data, self.train_labels = get_data(train)
            self.train_data = self.train_data.reshape((50000, 3, 32, 32))
            # 将图像数据格式转换为[height,width,channels]方便预处理
            self.train_data = self.train_data.transpose((0, 2, 3, 1))
            # 载入测试数据集
        else:
            self.test_data, self.test_labels = get_data()
            self.test_data = self.test_data.reshape((10000, 3, 32, 32))
            self.test_data = self.test_data.transpose((0, 2, 3, 1))
        pass

    # 从数据集中读取一个数据并对数据进行预处理返回一个数据对，如（data,label）
    def __getitem__(self, index):
        if self.train:
            img, label = self.train_data[index], self.train_labels[index]
        else:
            img, label = self.test_data[index], self.test_labels[index]
        img = Image.fromarray(img)
        # 图像预处理
        if self.transform is not None:
            img = self.transform(img)
        # 标签预处理
        if self.target_transform is not None:
            target = self.target_transform(label)

        return img, target

    def __len__(self):
        # 返回数据集的size
        if self.train:
            return len(self.train_data)
        else:
            return len(self.test_data)


#-------训练一次模型时需要调用的函数-------------#
def train(model, train_Dataset, train_loader, optimizer, criterion, epoch, use_gpu):        
    running_loss = 0.0
    running_acc = 0.0
    for i, data in enumerate(train_loader, 1):
        img, label = data
        # cuda
        if use_gpu:
            with torch.no_grad():
                img = Variable(img).cuda()
                label = Variable(label).cuda()
        else:
            with torch.no_grad():
                img = Variable(img)
                label = Variable(label)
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
    running_lossper = running_loss / (len(train_Dataset))
    running_accper =  running_acc / (len(train_Dataset))
    print('Train Loss: {:.6f}, Train Accuracy: {:.6f}'.format(running_lossper, running_accper))
    return running_lossper, running_accper

#---------测试一次需要调用的函数------------#
def test(model, test_Dataset, test_loader, criterion, epoch, use_gpu):
    model.eval()
    eval_loss = 0
    eval_acc = 0
    for data in test_loader:
        img, label = data
        if use_gpu:
            with torch.no_grad():
                img = Variable(img).cuda()
                label = Variable(label).cuda()
        else:
            with torch.no_grad():
                img = Variable(img)
                label = Variable(label)
        out = model(img)
        loss = criterion(out, label)
        eval_loss += loss.item() * label.size(0)
        _, pred = torch.max(out, 1)
        num_correct = (pred == label).sum()
        eval_acc += num_correct.item()
    eval_lossper = eval_loss / (len(test_Dataset))
    eval_accper = eval_acc / (len(test_Dataset))
    print('Test Loss: {:.6f}, Test Accuracy: {:.6f}'.format(eval_lossper, eval_accper))   
    return eval_lossper, eval_accper

#--------------------主函数开始------------------#
if __name__ == '__main__':
    # 预设参数
    class_num = 10
    batch_size = 128
    num_epoches = 30
    learning_rate = 0.001

    
    # 图像预处理函数，Compose会将多个transform操作包在一起
    # 对于彩色图像，色彩通道不存在平稳特性
    transform = transforms.Compose([
        # ToTensor是指把PIL.Image(RGB) 或者numpy.ndarray(H * W * C)
        # 从0到255的值映射到0到1的范围内，并转化成Tensor格式。
        transforms.ToTensor(),
        # Normalize函数将图像数据归一化到[-1,1]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ]
    )
    
    # 读取训练集和测试集
    train_Dataset = Cifar10_Dataset(True, transform, target_transform)
    print('size of train_Dataset:{}'.format(train_Dataset.__len__()))
    test_Dataset = Cifar10_Dataset(False, transform, target_transform)
    print('size of test_Dataset:{}'.format(test_Dataset.__len__()))
    train_loader = Data.DataLoader(dataset = train_Dataset, batch_size=batch_size, shuffle=True)
    test_loader = Data.DataLoader(dataset = test_Dataset, batch_size=batch_size, shuffle=False)

    #建立一个VGG16Net()模型
    model = Net()  # 图片大小是32x32,输入深度是1，最终输出的10类

    #判断是否使用GPU
    # 检验GPU是否可用
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)
    use_gpu = torch.cuda.is_available()  # 判断是否有GPU加速
    if use_gpu:
        model = model.cuda()
        
    #检测网络基本参数，需要使用torchsummary
    with torch.no_grad():
        for input_data, _ in train_loader:
            break
        # summary(model.to(hyperparams['device']), input.size()[1:], device=hyperparams['device'])
        # print(input_data.size())
        summary(model, input_data.size()[1:]) 
        
    # 定义loss和optimizer
    criterion = nn.CrossEntropyLoss() #定义损失函数为交叉熵（信息熵）
    optimizer = optim.SGD(model.parameters(), lr=learning_rate) #优化器使用SGD
    
    
    #训练和测试模型
    train_loss_list = []
    train_acc_list = []
    test_loss_list = []
    test_acc_list = []
    
    for epoch in range(num_epoches):
        print('#-------This is epoch {}---------#'.format(epoch + 1))      
        train_loss_tmp, train_accuracy_tmp = train(model, train_Dataset, train_loader, optimizer, criterion, epoch, use_gpu)
        train_loss_list.append(train_loss_tmp)
        train_acc_list.append(train_accuracy_tmp)
        test_loss_tmp, test_accuracy_tmp = test(model, test_Dataset, test_loader, criterion, epoch, use_gpu)
        test_loss_list.append(test_loss_tmp)
        test_acc_list.append(test_accuracy_tmp)       
    print('Test finished')
    
    #保存静态网络模型参数，并不是保留整个网络
    torch.save(model.state_dict(), 'LeNet.pth')
    
    # 绘制loss和accuraccy变化曲线
    epoch_list = range(1,num_epoches+1)
    
    plt.figure(1) #loss曲线
    plt.plot(epoch_list,train_loss_list,'b-*')
    plt.plot(epoch_list,test_loss_list,'r-^')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    
    plt.figure(2) #accuracy曲线
    plt.plot(epoch_list,train_acc_list,'b-*')
    plt.plot(epoch_list,test_acc_list,'r-^')
    plt.xlabel('epoch')
    plt.ylabel('accuracy')