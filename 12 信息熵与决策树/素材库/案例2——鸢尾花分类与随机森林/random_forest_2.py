# -*- coding: utf-8 -*-
"""
Created on Mon Sep 16 21:06:40 2024

@author: NING MEI
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.datasets import load_wine  #直接从sklearn里面读取红酒数据集
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import plot_tree
# 创建保存图片的目录
os.makedirs('figures', exist_ok=True)

# 加载wine数据集
wine = load_wine()
X, y = wine.data, wine.target  #读取红酒数据库

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 实例化随机森林分类器
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_features = 'log2')

# 训练模型
rf.fit(X_train, y_train)

# 预测测试集
y_pred = rf.predict(X_test)

# 计算准确率
#accuracy = accuracy_score(y_test, y_pred)
#print(accuracy)

# 重新定义一个函数来评估不同n_estimators下的准确率
def evaluate_n_estimators_wine(n_estimators_range):
    accuracies = []
    for n_estimators in n_estimators_range:
        rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, max_features = 'log2')
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_test)
        accuracies.append(accuracy_score(y_test, y_pred))
    return accuracies

# 定义n_estimators的范围
n_estimators_range = np.arange(1, 101, 10)

# 计算准确率
accuracies_wine = evaluate_n_estimators_wine(n_estimators_range)

# 绘制图形
plt.figure(figsize=(10, 6))
plt.plot(n_estimators_range, accuracies_wine, marker='o', label='Wine Dataset')
plt.title('Accuracy changes with n_estimators change')
plt.xlabel('n_estimators')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/random_forest_accuracy_vs_n_estimators.png', dpi=300, bbox_inches='tight')
print("已保存: figures/random_forest_accuracy_vs_n_estimators.png")
# plt.show()  # 如果需要显示图形，取消注释此行  


# 设置n_estimators为5
rf_small = RandomForestClassifier(n_estimators=5, random_state=42)
rf_small.fit(X_train, y_train)

# 为每棵树绘制结构
plt.figure(figsize=(20, 10))
for i, estimator in enumerate(rf_small.estimators_):
    plt.subplot(1, 5, i + 1)
    plot_tree(estimator, filled=True, max_depth=3, feature_names=wine.feature_names, class_names=wine.target_names)
    plt.title(f"Decision Tree {i + 1}")

plt.tight_layout()
plt.savefig('figures/random_forest_decision_trees.png', dpi=300, bbox_inches='tight')
print("已保存: figures/random_forest_decision_trees.png")
print("\n所有图形已保存到 figures/ 目录")
# plt.show()  # 如果需要显示图形，取消注释此行