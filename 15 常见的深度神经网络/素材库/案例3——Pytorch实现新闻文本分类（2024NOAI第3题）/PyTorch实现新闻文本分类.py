# -*- coding: utf-8 -*-
"""
Created on Sun Sep 29 19:12:39 2024

@author: NING MEI
"""

import torch
import torch_musa
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import nltk
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import precision_recall_fscore_support
# nltk.download("punkt") #如果没有punkt词库，可以现下载
#import nltk
#nltk.download('punkt')
# 加载新闻数据集
train_df = pd.read_csv("./data/train_news.csv")
test_df = pd.read_csv("./data/test_news.csv")


def preprocess(df, word2idx=None, label2idx=None, max_len=500):#当一段话单词数（包括标点）超过500的时候，截断该句；当单词数不足500时，在句子后面都补上统一的数字
    texts = df["text"].values
    labels = df["category"].values

    # 标签编码
    if label2idx is None:
        unique_labels = set(labels)
        print(unique_labels)
        label2idx = {label: idx for idx, label in enumerate(unique_labels)}
    labels = [label2idx[label] for label in labels]

    # 分词
    tokenized_texts = [word_tokenize(text.lower()) for text in texts]

    if word2idx is None:
        # 构建词汇表
        all_tokens = [token for text in tokenized_texts for token in text]
        vocab = Counter(all_tokens)
        vocab_size = 25000  #最多不会超过25000个词汇
        vocab = vocab.most_common(vocab_size - 2)
        word2idx = {word: idx + 2 for idx, (word, _) in enumerate(vocab)}
        word2idx["<unk>"] = 0
        word2idx["<pad>"] = 1

    # 数值化
    def encode_text(text):
        return [word2idx.get(word, word2idx["<unk>"]) for word in text]

    encoded_texts = [encode_text(text) for text in tokenized_texts]

    # 填充或截断
    padded_texts = [
        (
            text[:max_len]
            if len(text) > max_len
            else text + [word2idx["<pad>"]] * (max_len - len(text))
        )
        for text in encoded_texts
    ]

    return padded_texts, labels, word2idx, label2idx


# 划分训练集和测试集
X_train, y_train, word2idx, label2idx = preprocess(train_df)
X_test, y_test, _, _ = preprocess(test_df, word2idx, label2idx)
#print(X_test)

# 自定义Dataset类
class NewsDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = torch.tensor(texts, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

train_dataset = NewsDataset(X_train, y_train)
test_dataset = NewsDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

#打印Label的类别：
label_name = set(y_train)
print(label_name)
# 计算不同整数的数量
num_labels = len(label_name)
# 输出结果
print("label的取值可以有：",num_labels)


# 数出一个训练集中包含的不同单词数
# # 将二维数组展平为一个一维数组
flattened_array = [item for sublist in X_train for item in sublist]
# 使用集合去除重复的元素
unique_elements = set(flattened_array)
# 计算不同整数的数量
num_unique_elements = len(unique_elements)
print("训练集的Feature中包含的不同的单词（标点）数为：", num_unique_elements-1)

## 数出测试集中，新出现的单词数
# 初始化计数器
zero_count = 0
for row in X_test:
    for element in row:
        if element == 0:
            zero_count += 1
print("测试集中出现不识别的单词（标点）个数：", zero_count)
# # 将二维数组展平为一个一维数组
flattened_array = [item for sublist in X_test for item in sublist]
# 使用集合去除重复的元素
unique_elements = set(flattened_array)
# 计算不同整数的数量
num_unique_elements = len(unique_elements)
print("测试集的Feature中包含多少种可以识别的单词（标点）数为：", num_unique_elements-2) #去掉0和1，这两类


# 定义双向LSTM模型
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, pad_idx):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim,padding_idx=pad_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional = True) #双向LSTM关键修改位置
        self.fc = nn.Linear(2 * hidden_dim, num_classes) #双向LSTM关键修改位置

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_output, (hidden, cell) = self.lstm(embedded)
        # 我们只需要最后一个时间步的输出
        last_hidden = torch.cat((hidden[-2], hidden[-1]), dim=1) #双向LSTM关键修改位置
        logits = self.fc(last_hidden)
        return logits

# 模型参数
embedding_dim = 128
hidden_dim = 64
vocab_size = len(word2idx)
num_classes = 4
pad_idx = word2idx["<pad>"]

# 实例化模型
model = LSTMClassifier(vocab_size, embedding_dim, hidden_dim, num_classes, pad_idx)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

# 训练模型
# 检测并使用MUSA设备
if hasattr(torch, 'musa') and torch.musa.is_available():
    device = torch.device("musa:0")
    print(f'使用设备: MUSA ({device})')
elif torch.cuda.is_available():
    device = torch.device("cuda:0")
    print(f'使用设备: CUDA ({device})')
else:
    device = torch.device("cpu")
    print(f'使用设备: CPU ({device})')
    print('警告: MUSA 和 CUDA 都不可用，使用 CPU 训练')

model = model.to(device)
print(f'模型参数设备: {next(model.parameters()).device}')
num_epochs = 10
history = {"train_loss": [], "train_acc": []}
def categorical_accuracy(preds, y):
    max_preds = preds.argmax(dim=1, keepdim=True)
    correct = max_preds.squeeze(1).eq(y)
    return correct.sum() / y.shape[0]
for epoch in range(num_epochs):
    epoch_loss = 0
    epoch_acc = 0
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()
        inputs, targets = batch
        # 将数据移动到设备
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)
        acc = categorical_accuracy(logits, targets)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        epoch_acc += acc.item()
    history["train_loss"].append(epoch_loss / len(train_loader))
    history["train_acc"].append(epoch_acc / len(train_loader))
    print(f'Epoch {epoch+1}/{num_epochs}, Xiao Ai Train Loss: {epoch_loss/len(train_loader):.4f}, Xiao Ai Train Accuracy: {epoch_acc/len(train_loader):.4f}')

# 在测试数据上评估模型
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for batch in test_loader:
        inputs, targets = batch
        # 将数据移动到设备
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        _, predicted = torch.max(logits, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()

print(f'Xiao Ai Test Accuracy: {correct/total:.4f}')

print(history)
def plot_training(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax1 = plt.subplots()

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="blue")
    ax1.plot(epochs, history["train_loss"], color="blue", label="Train Loss")
    ax1.tick_params(axis="y", labelcolor="blue")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Accuracy", color="red")
    ax2.plot(epochs, history["train_acc"], color="red", label="Train Accuracy")
    ax2.tick_params(axis="y", labelcolor="red")

    fig.tight_layout()
    plt.title("Training Loss and Accuracy")
    
    # 创建保存图片的目录
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/news_classification_training_curve.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/news_classification_training_curve.png")
    plt.close()
    # plt.show()  # 如果需要显示图形，取消注释此行
plot_training(history)

def precision_recall_f1_method1(preds, labels, num_classes):
    true_positives = [0] * num_classes
    false_positives = [0] * num_classes
    false_negatives = [0] * num_classes

    for p, t in zip(preds, labels):
        if p == t:
            true_positives[p] += 1
        else:
            false_positives[p] += 1
            false_negatives[t] += 1

    precisions = []
    recalls = []
    f1s = []
    for i in range(num_classes):
        precision = true_positives[i] / (true_positives[i] + false_positives[i] + 1e-10)
        recall = true_positives[i] / (true_positives[i] + false_negatives[i] + 1e-10)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return precisions, recalls, f1s

#直接使用sklearn中自带的函数，可以快速计算，这里是个trick，知道当然可以用
from sklearn.metrics import precision_recall_fscore_support
def precision_recall_f1_method2(preds, labels, num_classes):
    # 使用sklearn的precision_recall_fscore_support函数来计算精确率、召回率和F1分数
    precisions, recalls, f1_scores, _ = precision_recall_fscore_support(labels, preds, average=None, labels=range(num_classes))
    return precisions, recalls, f1_scores

def evaluate(model, dataloader, criterion, num_labels):
    model.eval()
    loss_total = 0
    correct_total = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            inputs, targets = batch
            # 将数据移动到设备
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss_total += loss.item() * targets.size(0)
            _, predicted = torch.max(logits, 1)
            total += targets.size(0)
            correct_total += (predicted == targets).sum().item()
            all_preds.extend(predicted.tolist())
            all_labels.extend(targets.tolist())

    avg_loss = loss_total / total
    avg_acc = correct_total / total

    precisions, recalls, f1s = precision_recall_f1_method1(all_preds, all_labels, num_labels)
    return avg_loss, avg_acc, precisions, recalls, f1s

# Assuming num_classes is known and defined
test_loss, test_acc, test_precisions, test_recalls, test_f1s = evaluate(model, test_loader, criterion, num_labels)

print(f"Xiao Ai Test Accuracy: {test_acc:.4f}")

for i in range(num_labels):
    print(
        f"Xiao Ai Category {list(label_name)[i]}: Precision: {test_precisions[i]:.4f}, Recall: {test_recalls[i]:.4f}, F1: {test_f1s[i]:.4f}"
    )