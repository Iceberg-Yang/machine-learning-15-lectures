# -*- coding: utf-8 -*-
"""
Created on Tue Aug 11 20:55:07 2020

@author：Zheng Zijie
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import os
from mpl_toolkits.mplot3d import Axes3D

# 创建保存图片的目录
os.makedirs('figures', exist_ok=True)

plt.figure(1, figsize=(10, 6))
x = np.arange(-5,5,0.01)
y = x*x+2*x
plt.plot(x,y)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Convex Function: y = x² + 2x (Full Range)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/convexfunction_example_1.png', dpi=300, bbox_inches='tight')
print("已保存: figures/convexfunction_example_1.png")
plt.close()

plt.figure(2, figsize=(10, 6))
x = np.arange(-2,0,0.01)
y = x*x+2*x
plt.plot(x,y)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Convex Function: y = x² + 2x (Zoomed)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/convexfunction_example_2.png', dpi=300, bbox_inches='tight')
print("已保存: figures/convexfunction_example_2.png")
plt.close()

plt.figure(3, figsize=(10, 6))
x = np.arange(-5,5,0.01)
y = abs(x)
plt.plot(x,y)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Non-convex Function: y = |x|')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/convexfunction_example_3.png', dpi=300, bbox_inches='tight')
print("已保存: figures/convexfunction_example_3.png")
plt.close()

fig4 = plt.figure(4, figsize=(10, 8))
a = np.arange(-3,5,0.01)
b = np.arange(-3,5,0.01)
A,B = np.meshgrid(a,b)
x1 = 0
y1 = 1
x2 = 1
y2 = 2
los = (A+B*x1-y1)**2+(A+B*x2-y2)**2
ax = Axes3D(fig4)
ax.plot_surface(A, B, los, alpha= 0.8,cmap= 'rainbow')
ax.contour(A,B,los,zdir= 'z', offset=0,cmap= "rainbow") #生成z方向投影，投到x-y平面
ax.set_xlabel('A')
ax.set_ylabel('B')
ax.set_zlabel('Loss')
ax.set_title('3D Loss Surface')
plt.tight_layout()
plt.savefig('figures/convexfunction_example_4_3d.png', dpi=300, bbox_inches='tight')
print("已保存: figures/convexfunction_example_4_3d.png")
plt.close()
# plt.show()  # 如果需要显示图形，取消注释此行