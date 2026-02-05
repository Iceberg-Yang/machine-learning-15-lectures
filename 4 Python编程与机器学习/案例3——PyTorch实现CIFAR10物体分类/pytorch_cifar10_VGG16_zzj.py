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
import cv2
from torchsummary import summary



# ----------------------------------------------------------------------------------------------------------------------
class Net(nn.Module):

    def __init__(self):
        super(Net,self).__init__()
        # 输入shape 3*32*32
        self.conv1 = nn.Conv2d(3,64,3,padding=1)        # 64*32*32
        self.conv2 = nn.Conv2d(64,64,3,padding=1)       # 64*32*32
        self.pool1 = nn.MaxPool2d(2, 2)                 # 64*16*16
        self.bn1 = nn.BatchNorm2d(64)                   # 64*16*16
        self.relu1 = nn.ReLU()                          # 64*16*16

        self.conv3 = nn.Conv2d(64,128,3,padding=1)      # 128*16*16
        self.conv4 = nn.Conv2d(128, 128, 3,padding=1)   # 128*16*16
        self.pool2 = nn.MaxPool2d(2, 2, padding=1)      # 128*9*9
        self.bn2 = nn.BatchNorm2d(128)                  # 128*9*9
        self.relu2 = nn.ReLU()                          # 128*9*9

        self.conv5 = nn.Conv2d(128,128, 3,padding=1)    # 128*9*9
        self.conv6 = nn.Conv2d(128, 128, 3,padding=1)   # 128*9*9
        self.conv7 = nn.Conv2d(128, 128, 1,padding=0)   # 128*9*9 -> 手动padding到128*11*11
        self.pool3 = nn.MaxPool2d(2, 2, padding=1)      # 128*6*6
        self.bn3 = nn.BatchNorm2d(128)                  # 128*6*6
        self.relu3 = nn.ReLU()                          # 128*6*6

        self.conv8 = nn.Conv2d(128, 256, 3,padding=1)   # 256*6*6
        self.conv9 = nn.Conv2d(256, 256, 3, padding=1)  # 256*6*6
        self.conv10 = nn.Conv2d(256, 256, 1, padding=0) # 256*6*6 -> 手动padding到256*8*8
        self.pool4 = nn.MaxPool2d(2, 2, padding=1)      # 256*5*5
        self.bn4 = nn.BatchNorm2d(256)                  # 256*5*5
        self.relu4 = nn.ReLU()                          # 256*5*5

        self.conv11 = nn.Conv2d(256, 512, 3, padding=1) # 512*5*5
        self.conv12 = nn.Conv2d(512, 512, 3, padding=1) # 512*5*5
        self.conv13 = nn.Conv2d(512, 512, 1, padding=0) # 512*5*5 -> 手动padding到512*7*7
        self.pool5 = nn.MaxPool2d(2, 2, padding=1)      # 512*4*4
        self.bn5 = nn.BatchNorm2d(512)                  # 512*4*4
        self.relu5 = nn.ReLU()                          # 512*4*4

        self.fc14 = nn.Linear(512*4*4,1024)             # 1*1024
        self.drop1 = nn.Dropout2d()                     # 1*1024
        self.fc15 = nn.Linear(1024,1024)                # 1*1024
        self.drop2 = nn.Dropout2d()                     # 1*1024
        self.fc16 = nn.Linear(1024,10)                  # 1*10

    def forward(self,x):
        # 数据应该在调用 forward 之前就已经在正确的设备上
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool1(x)
        x = self.bn1(x)
        x = self.relu1(x)


        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        x = self.conv5(x)
        x = self.conv6(x)
        x = F.pad(self.conv7(x), (1, 1, 1, 1))  # 手动添加padding: 128*9*9 -> 128*11*11
        x = self.pool3(x)
        x = self.bn3(x)
        x = self.relu3(x)

        x = self.conv8(x)
        x = self.conv9(x)
        x = F.pad(self.conv10(x), (1, 1, 1, 1))  # 手动添加padding: 256*6*6 -> 256*8*8
        x = self.pool4(x)
        x = self.bn4(x)
        x = self.relu4(x)

        x = self.conv11(x)
        x = self.conv12(x)
        x = F.pad(self.conv13(x), (1, 1, 1, 1))  # 手动添加padding: 512*5*5 -> 512*7*7
        x = self.pool5(x)
        x = self.bn5(x)
        x = self.relu5(x)
        # print(" x shape ",x.size())
        x = x.view(-1,512*4*4)
        x = F.relu(self.fc14(x))
        x = self.drop1(x)
        x = F.relu(self.fc15(x))
        x = self.drop2(x)
        x = self.fc16(x)

        return x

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
def train(model, train_Dataset, train_loader, optimizer, criterion, epoch, device):        
    model.train()  # 确保模型处于训练模式
    running_loss = 0.0
    running_acc = 0.0
    for i, data in enumerate(train_loader, 1):
        img, label = data
        # 将数据移动到设备（MUSA/CUDA/CPU）
        img = img.to(device)
        label = label.to(device)
        # 验证数据在正确设备上（仅第一个batch打印一次）
        if i == 1 and epoch == 0:
            print(f'训练数据设备: img={img.device}, label={label.device}, model参数设备: {next(model.parameters()).device}')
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
def test(model, test_Dataset, test_loader, criterion, epoch, device):
    model.eval()
    eval_loss = 0
    eval_acc = 0
    for data in test_loader:
        img, label = data
        # 将数据移动到设备（MUSA/CUDA/CPU）
        img = img.to(device)
        label = label.to(device)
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
    num_epoches = 15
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

    #判断是否使用GPU/MUSA
    # 检测设备：优先使用 MUSA（摩尔线程），然后是 CUDA，最后是 CPU
    # 注意：MUSA 可能不支持某些卷积配置，如果遇到错误会自动回退到 CPU
    if hasattr(torch, 'musa') and torch.musa.is_available():
        device = torch.device("musa:0")
        print(f'尝试使用设备: {device}')
        print('注意：如果 MUSA 不支持某些操作，将自动回退到 CPU')
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f'使用设备: {device}')
    else:
        device = torch.device("cpu")
        print(f'使用设备: {device}')
    
    model = model.to(device)
    # 验证模型参数在正确设备上
    print(f'模型参数设备: {next(model.parameters()).device}')
        
    #检测网络基本参数，需要使用torchsummary
    # 注意：summary 仅用于显示模型结构，在 CPU 上执行即可
    # 实际训练仍会在 MUSA/CUDA 设备上进行
    with torch.no_grad():
        for input_data, _ in train_loader:
            break
        # 临时将模型移到 CPU 进行 summary（torchsummary 可能不支持 MUSA）
        model_cpu = model.cpu()
        summary(model_cpu, input_data.size()[1:], device='cpu')
        # 将模型移回原设备
        model = model_cpu.to(device) 
        
    # 定义loss和optimizer
    criterion = nn.CrossEntropyLoss() #定义损失函数为交叉熵（信息熵）
    optimizer = optim.SGD(model.parameters(), lr=learning_rate) #优化器使用SGD
    
    
    #训练和测试模型
    train_loss_list = []
    train_acc_list = []
    test_loss_list = []
    test_acc_list = []
    
    # 用于跟踪是否已切换到 CPU
    device_switched = False
    
    for epoch in range(num_epoches):
        print('#-------This is epoch {}---------#'.format(epoch + 1))
        try:
            train_loss_tmp, train_accuracy_tmp = train(model, train_Dataset, train_loader, optimizer, criterion, epoch, device)
            train_loss_list.append(train_loss_tmp)
            train_acc_list.append(train_accuracy_tmp)
            test_loss_tmp, test_accuracy_tmp = test(model, test_Dataset, test_loader, criterion, epoch, device)
            test_loss_list.append(test_loss_tmp)
            test_acc_list.append(test_accuracy_tmp)
        except RuntimeError as e:
            if 'MUDNN' in str(e) or 'musa' in str(e).lower() or 'ConvBwdData' in str(e):
                if not device_switched and device.type == 'musa':
                    print(f'\n检测到 MUSA 不支持的操作: {e}')
                    print('自动切换到 CPU 设备继续训练...')
                    device = torch.device("cpu")
                    model = model.to(device)
                    optimizer = optim.SGD(model.parameters(), lr=learning_rate)  # 重新创建优化器
                    device_switched = True
                    print(f'已切换到设备: {device}')
                    # 重试当前 epoch
                    train_loss_tmp, train_accuracy_tmp = train(model, train_Dataset, train_loader, optimizer, criterion, epoch, device)
                    train_loss_list.append(train_loss_tmp)
                    train_acc_list.append(train_accuracy_tmp)
                    test_loss_tmp, test_accuracy_tmp = test(model, test_Dataset, test_loader, criterion, epoch, device)
                    test_loss_list.append(test_loss_tmp)
                    test_acc_list.append(test_accuracy_tmp)
                else:
                    raise  # 如果已经切换过或不是 MUSA 错误，重新抛出异常
            else:
                raise  # 其他类型的错误直接抛出       
    print('Test finished')
    
    #保存静态网络模型参数，并不是保留整个网络
    torch.save(model.state_dict(), 'VGG16.pth')
    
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
    
    
    