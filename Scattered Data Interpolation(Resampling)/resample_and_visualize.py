import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
import os

# ------------------------------------------------------------------------------------
# 1. 修正后的数据读取函数：从 CSV 加载
# ------------------------------------------------------------------------------------
def get_raw_data_from_csv(file_path):
    """
    从指定的 CSV 文件中读取非结构化点数据
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}，请先运行生成脚本！")
    
    # 使用 numpy 读取，skip_header=1 跳过表头 "X_coord,Y_coord,Value"
    # delimiter="," 指定逗号分隔
    data = np.genfromtxt(file_path, delimiter=",", skip_header=1)
    
    # 提取列
    x = data[:, 0]  # 第一列 X
    y = data[:, 1]  # 第二列 Y
    v = data[:, 2]  # 第三列 Value
    
    print(f"--- 成功从 CSV 加载了 {len(x)} 个节点数据 ---")
    return x, y, v

# ------------------------------------------------------------------------------------
# 2. 重采样核心逻辑 (保持不变)
# ------------------------------------------------------------------------------------
def resample_to_grid(x_raw, y_raw, v_raw, mesh_step=1.0):
    """
    Scattered Data Interpolation (非结构化数据插值)
    """
    # 确定原始数据的边界，使网格自适应 (或者固定 0-100)
    x_min, x_max = 0, 100
    y_min, y_max = 0, 100
    
    # 生成目标网格坐标 (Structured Grid)
    grid_x_vec = np.arange(x_min, x_max + mesh_step, mesh_step)
    grid_y_vec = np.arange(y_min, y_max + mesh_step, mesh_step)
    grid_x, grid_y = np.meshgrid(grid_x_vec, grid_y_vec)
    
    # 执行插值：将散点投影到网格上
    # 'linear' 适合连续物理场，'nearest' 速度最快但有锯齿
    grid_v = griddata((x_raw, y_raw), v_raw, (grid_x, grid_y), method='linear')
    
    return grid_x, grid_y, grid_v

if __name__ == "__main__":
    # 定义文件路径
    CSV_PATH = "unstructured_data.csv"

    # --- A. 从 CSV 加载原始散点 ---
    try:
        x_raw, y_raw, v_raw = get_raw_data_from_csv(CSV_PATH)
    except Exception as e:
        print(f"错误: {e}")
        exit()

    # --- B. 执行重采样 (设置步长) ---
    # 试试 1.0 (100x100) 或 0.5 (200x200)
    MESH_STEP = 1.0  
    gx, gy, gv = resample_to_grid(x_raw, y_raw, v_raw, mesh_step=MESH_STEP)

    # --- C. 可视化对比 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # 左图：原始 CSV 散点分布
    ax1.scatter(x_raw, y_raw, c=v_raw, cmap='RdYlBu_r', s=20, edgecolors='none', alpha=0.8)
    ax1.set_title(f"Original Data (from CSV)\n{len(x_raw)} Points")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")

    # 右图：重采样后的结构化矩阵
    # 使用 imshow 将其作为“图像/矩阵”显示
    im = ax2.imshow(gv, extent=(0, 100, 0, 100), origin='lower', 
                    cmap='RdYlBu_r', interpolation='nearest')
    plt.colorbar(im, ax=ax2, label='Physical Value')
    ax2.set_title(f"Resampled Grid (Mesh Step = {MESH_STEP})\nShape: {gv.shape}")
    
    plt.tight_layout()
    plt.show()

    # --- D. 3D 效果检查 ---
    fig3d = plt.figure(figsize=(10, 8))
    ax3d = fig3d.add_subplot(111, projection='3d')
    # 绘制重构后的平滑曲面
    surf = ax3d.plot_surface(gx, gy, gv, cmap='RdYlBu_r', edgecolor='none', alpha=0.9)
    ax3d.set_title(f"Reconstructed Surface from CSV\nStep: {MESH_STEP}")
    plt.show()