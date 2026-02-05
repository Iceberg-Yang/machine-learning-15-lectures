#!/usr/bin/env python
# coding: utf-8


# logistic_regression_experiment
import os
import struct
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import linear_model #调用sklearn里面的linear_regression函数
from sklearn.metrics import classification_report  # 预测回归结果分析工具

def load_datafromexcel(path): 
    #从dataset文件夹里面读取csv文件，为了方便起见，我们所有的文件都从dataset的文件夹里面读取, 
    #统一格式为：第0行为header行，第0列为index列，最后一列是label
    Sample_csv = pd.read_csv(path, header = 0, index_col = 0)
    Sample = Sample_csv.values  #转成numpy数组
    y = Sample[:,Sample.shape[1]-1]
    #print(y)
    X = Sample[:,0:Sample.shape[1]-1]
    #print(X)
    return X,y

if __name__ == '__main__':
    X_train, y_train = load_datafromexcel(path = 'logistic_regression_illness_train.csv')  #读取训练集数据
    clf =  linear_model.LogisticRegression(C=1e10) #使用Logistic回归模型进行拟合
    print(clf)
    clf.fit(X_train,y_train) #生成模型
    print(clf.coef_)
    a = clf.coef_[0]
    b = clf.intercept_
    
    
    # 创建保存图片的目录
    os.makedirs('figures', exist_ok=True)
    
    #画图
    plt.figure(1, figsize=(10, 6))
    plt.plot(X_train, y_train,'b+', label='Training Data') #画出原始数据
    plt.xlabel('Temperature')
    plt.ylabel('Illness')
    plt.title('Logistic Regression: Training Data')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/logistic_regression_train_data.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/logistic_regression_train_data.png")
    plt.close()
    
    #画出模型拟合
    xx = np.arange(36,40,0.01)
    zz = b + a * xx
    yy = 1/(1 + np.exp(-zz))
    
    X_test, y_test = load_datafromexcel(path = 'logistic_regression_illness_test.csv')  #读取测试集数据
    
    plt.figure(2, figsize=(10, 6))
    plt.plot(X_train, y_train,'b+', label='Training Data') #
    plt.plot(X_test,y_test,'^r', label='Test Data')
    plt.plot(xx,yy,'k-', label='Logistic Fit')
    plt.xlabel('Temperature')
    plt.ylabel('Illness')
    plt.title('Logistic Regression: Model Fit')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/logistic_regression_model_fit.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/logistic_regression_model_fit.png")
    plt.close()
    # plt.show()  # 如果需要显示图形，取消注释此行
    
    # training set的拟合准确率
    y_predict_train = clf.predict(X_train)
    print(classification_report(y_train,y_predict_train))
    
    # testing set的拟合准确率
    y_predict_test = clf.predict(X_test)
    print(classification_report(y_test,y_predict_test))
    





