# -*- coding: utf-8 -*-
"""
Created on Tue Sep 24 17:05:07 2024

@author: NING MEI
"""


import matplotlib.pyplot as plt
import numpy as np
import os

from sklearn.datasets import make_gaussian_quantiles
from sklearn.ensemble import AdaBoostClassifier
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Construct dataset
X1, y1 = make_gaussian_quantiles(
    cov=2.0, n_samples=200, n_features=2, n_classes=2, random_state=1
)
X2, y2 = make_gaussian_quantiles(
    mean=(3, 3), cov=1.5, n_samples=300, n_features=2, n_classes=2, random_state=1
)
X = np.concatenate((X1, X2))
y = np.concatenate((y1, -y2 + 1))

def plot_randomforest(X,y,n_estimators):
    # Create and fit a Random Forest classifier
    clf = RandomForestClassifier(max_depth = 10, n_estimators = n_estimators)
    
    
    clf.fit(X, y)
    
    plot_colors = "br"
    plot_step = 0.02
    class_names = "AB"
    
    plt.figure(figsize=(10, 5))
    
    # Plot the decision boundaries
    ax = plt.subplot(121)
    disp = DecisionBoundaryDisplay.from_estimator(
        clf,
        X,
        cmap=plt.cm.Paired,
        response_method="predict",
        ax=ax,
        xlabel="x",
        ylabel="y",
    )
    x_min, x_max = disp.xx0.min(), disp.xx0.max()
    y_min, y_max = disp.xx1.min(), disp.xx1.max()
    plt.axis("tight")
    
    # Plot the training points
    for i, n, c in zip(range(2), class_names, plot_colors):
        idx = np.where(y == i)
        plt.scatter(
            X[idx, 0],
            X[idx, 1],
            c=c,
            s=20,
            edgecolor="k",
            label="Class %s" % n,
        )
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.legend(loc="upper right")
    plt.title("Decision Boundary with " + str(n_estimators) + " Estimators")
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.35)
    
    # 保存图片
    plt.savefig(f'figures/randomforest_n_estimators_{n_estimators}.png', dpi=300, bbox_inches='tight')
    print(f"已保存: figures/randomforest_n_estimators_{n_estimators}.png")
    plt.close()  # 关闭图形以释放内存
    # plt.show()  # 如果需要显示图形，取消注释此行

# 创建保存图片的目录
os.makedirs('figures', exist_ok=True)

plot_randomforest(X,y,n_estimators = 1)
plot_randomforest(X,y,n_estimators = 5)
plot_randomforest(X,y,n_estimators = 10)
plot_randomforest(X,y,n_estimators = 50)
plot_randomforest(X,y,n_estimators = 200)

print("\n所有图形已保存到 figures/ 目录")


