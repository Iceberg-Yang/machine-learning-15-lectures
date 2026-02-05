# -*- coding: utf-8 -*-
"""
Created on Mon Aug 10 16:44:35 2020

Kidge Regression（岭回归，新冠疫情）

author: zzj
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from sklearn.linear_model import Ridge
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


def lagrangian_interplot(x_sample, y_sample, x):
    y = np.zeros(len(x))
    for n in range(len(y)):
        for i in range(len(x_sample)):
            y_addtemp = y_sample[i]
            for j in range(len(x_sample)):
                if j != i:
                    y_addtemp = y_addtemp * (x[n]-x_sample[j])/(x_sample[i]-x_sample[j])
            y[n] = y[n] + y_addtemp
    return y  

if __name__ == "__main__":
    # 创建保存图片的目录
    os.makedirs('figures', exist_ok=True)
    
    data=pd.read_csv("data_covid19mar.csv") #读取covid193月分的数据
    #print(data)
    x_sample = data['Mar']
    y_sample = data['Num_of_cases'] 
    x_sample = np.array(x_sample).reshape(-1,1) #sklearn 要求所有的feature都是二维数组，遇到这种问题直接百度    

    #----原始数据-------#
    plt.figure(1, figsize=(10, 6))
    plt.title('Original Data')
    plt.plot(x_sample,y_sample,'*')
    plt.xlabel(u"Mar")
    plt.ylabel(u"No. of Cases")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/01_original_data.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/01_original_data.png") 
    
    #---拉格朗日插值公式---任意次多项式插值# 
    plt.figure(2, figsize=(10, 6)) 
    plt.title('Lagrange Interpolation Formula')
    plt.plot(x_sample,y_sample,'*', label='Original Data')
    plt.xlabel(u"Mar")
    plt.ylabel(u"No. of Cases")
    #plt.ylim(-10,1000)
    x = np.arange(16,31.1,0.1)
    y_lagrangian = lagrangian_interplot(x_sample,y_sample,x)
    plt.plot(x,y_lagrangian, label='Lagrange Interpolation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/02_lagrange_interpolation.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/02_lagrange_interpolation.png")
    
    #---线性回归-------#
    clf_linear = Ridge(alpha=1e-6)
    clf_linear.fit(x_sample,y_sample)
    #-----function a+bx-----#
    a = clf_linear.intercept_  #----截距
    print(a)
    b = clf_linear.coef_  #----斜率
    print(b)
    
    plt.figure(3, figsize=(10, 6))
    plt.title('Linear Regression')
    plt.plot(x_sample,y_sample,'*', label='Original Data')
    x = np.arange(16,31.1,0.1)
    x = x.reshape(-1,1)
    y_linear = clf_linear.predict(x)
    plt.plot(x,y_linear, label=f'Linear Fit: y = {a:.2f} + {b[0]:.2f}x')    
    plt.xlabel(u"Mar")
    plt.ylabel(u"No. of Cases")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/03_linear_regression.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/03_linear_regression.png")

    #---二次函数回归-------#
    poly_reg  = PolynomialFeatures(degree=2)  #多项式回归得算法直接调用
    x_poly = poly_reg.fit_transform(x_sample)
    #print(x_poly)
    clf_poly2 = Ridge(alpha = 0.01)
    clf_poly2.fit(x_poly,y_sample)    
    
    plt.figure(4, figsize=(10, 6))
    plt.title('Quadratic Regression')
    plt.plot(x_sample,y_sample,'*', label='Original Data')
    x = np.arange(16,31.1,0.1)
    x = x.reshape(-1,1)
    y_poly2 = clf_poly2.predict(poly_reg.fit_transform(x))
    plt.plot(x,y_poly2, label='Quadratic Fit')
    plt.xlabel(u"Mar")
    plt.ylabel(u"No. of Cases")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/04_quadratic_regression.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/04_quadratic_regression.png")
    
    
    #---10次函数回归--通过正则化系数选择-----#
    poly_reg  = PolynomialFeatures(degree=10) 
    x_poly = poly_reg.fit_transform(x_sample)
    #print(x_poly)
    clf_poly2 = Ridge(alpha = 5)
    clf_poly2.fit(x_poly,y_sample)    
    
    plt.figure(5, figsize=(10, 6))
    plt.title('10-order Polynomial Regression')
    plt.plot(x_sample,y_sample,'*', label='Original Data')
    x = np.arange(16,31.1,0.1)
    x = x.reshape(-1,1)
    y_poly2 = clf_poly2.predict(poly_reg.fit_transform(x))
    plt.plot(x,y_poly2, label='10-order Polynomial Fit')
    plt.xlabel(u"Mar")
    plt.ylabel(u"No. of Cases")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/05_10order_polynomial_regression.png', dpi=300, bbox_inches='tight')
    print("已保存: figures/05_10order_polynomial_regression.png")
    
    print("\n所有图形已保存到 figures/ 目录")
    # plt.show()  # 如果需要显示图形，取消注释此行

    

    