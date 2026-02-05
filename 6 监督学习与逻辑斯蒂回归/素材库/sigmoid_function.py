# -*- coding: utf-8 -*-
"""
Created on Sun Apr  9 21:05:50 2023

@author: NING MEI
"""


import numpy as np
import matplotlib.pyplot as plt
import os

# 创建保存图片的目录
os.makedirs('figures', exist_ok=True)

x = np.arange(-10,10,0.01)
theta0 = 2
theta1 = 1
# theta1 改变
plt.figure(1, figsize=(10, 6))
y = 1/(1+np.exp(-(theta0+theta1*x)))
plt.plot(x,y, label='theta1=1')
theta1 = 2
y = 1/(1+np.exp(-(theta0+theta1*x)))
plt.plot(x,y,'--', label='theta1=2')
theta1 = 0.5
y = 1/(1+np.exp(-(theta0+theta1*x)))
plt.plot(x,y,'--', label='theta1=0.5')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Sigmoid Function: Effect of theta1')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/sigmoid_function_theta1.png', dpi=300, bbox_inches='tight')
print("已保存: figures/sigmoid_function_theta1.png")
plt.close()

# theta0 改变
theta1 = 1
theta0 = -2
plt.figure(2, figsize=(10, 6))
y = 1/(1+np.exp(-(theta0+theta1*x)))
plt.plot(x,y, label='theta0=-2')
theta0 = 0
y = 1/(1+np.exp(-(theta0+theta1*x)))
plt.plot(x,y,'--', label='theta0=0')
theta0 = 2
y = 1/(1+np.exp(-(theta0+theta1*x)))
plt.plot(x,y,'--', label='theta0=2')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Sigmoid Function: Effect of theta0')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/sigmoid_function_theta0.png', dpi=300, bbox_inches='tight')
print("已保存: figures/sigmoid_function_theta0.png")
plt.close()
# plt.show()  # 如果需要显示图形，取消注释此行
