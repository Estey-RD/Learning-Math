import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def gaussian_2d(x, y, cx, cy, amp, sigma):
    """通用的2D高斯函数"""
    dist_sq = (x - cx)**2 + (y - cy)**2
    return amp * np.exp(-dist_sq / (2 * sigma**2))

def physical_field(x, y, sources):
    """根据输入的多个源计算物理场"""
    val = np.zeros_like(x)
    for s in sources:
        val += gaussian_2d(x, y, s['cx'], s['cy'], s['amp'], s['sigma'])
    val += 5 * np.sin(x/10) * np.cos(y/10)
    return val

if __name__ == "__main__":
    np.random.seed(42)

    # ------------------------------------------------------------------------------------
    # 1. 配置参数：定义源
    FIELD_SOURCES = [
        {'cx': 25, 'cy': 75, 'amp': 100, 'sigma': 20},
        {'cx': 75, 'cy': 25, 'amp': -40, 'sigma': 15}
    ]

    # ------------------------------------------------------------------------------------
    # 2. 生成非结构化随机点
    N_POINTS = 1200
    x_raw = np.random.uniform(0, 100, N_POINTS)
    y_raw = np.random.uniform(0, 100, N_POINTS)

    # 计算物理值
    values = physical_field(x_raw, y_raw, FIELD_SOURCES)

    # ------------------------------------------------------------------------------------
    # 新增：保存数据到 CSV
    # ------------------------------------------------------------------------------------
    # 将三个 1D 数组组合成 (1200, 3) 的矩阵
    data_to_save = np.column_stack((x_raw, y_raw, values))
    
    csv_filename = "unstructured_data.csv"
    
    # 保存为 CSV，包含表头，保留 6 位小数
    np.savetxt(csv_filename, data_to_save, delimiter=",", 
               header="X_coord,Y_coord,Value", 
               comments='', fmt="%.6f")
    
    print(f"--- 数据已导出至: {csv_filename} ---")

    # ------------------------------------------------------------------------------------
    # 3. 可视化 (逻辑保持不变)
    fig = plt.figure(figsize=(16, 7))

    # 左图：2D
    ax1 = fig.add_subplot(121)
    sc1 = ax1.scatter(x_raw, y_raw, c=values, cmap='RdYlBu_r', s=35, edgecolors='none')
    plt.colorbar(sc1, ax=ax1, label='Physical Value')
    ax1.set_title("2D View: Flat Heatmap")
    ax1.set_xlabel("X Location")
    ax1.set_ylabel("Y Location")
    ax1.grid(True, linestyle='--', alpha=0.3)

    # 右图：3D
    ax2 = fig.add_subplot(122, projection='3d')
    sc2 = ax2.scatter(x_raw, y_raw, values, c=values, cmap='RdYlBu_r', s=35, edgecolors='none')
    ax2.plot(x_raw, y_raw, np.full_like(values, min(values)-10), 'o', color='gray', markersize=2, alpha=0.1)
    ax2.set_title("3D View: Value Mapped to Height")
    ax2.set_xlabel("X Location")
    ax2.set_ylabel("Y Location")
    ax2.set_zlabel("Physical Value (Height)")
    ax2.view_init(elev=30, azim=-60)

    plt.tight_layout()
    plt.savefig("physical_field_3d.png", dpi=300)
    print("--- 图像已保存为: physical_field_3d.png ---")
    plt.show()