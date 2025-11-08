import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from pylab import mpl

mpl.rcParams["font.sans-serif"] = ["SimHei"]
mpl.rcParams['axes.unicode_minus'] = False


def visualize_spectral_data(file_path, output_dir='./figures'):
    """
    可视化金桔光谱数据
    """
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"读取文件: {file_path}")

    # 读取Excel文件
    df = pd.read_excel(file_path)

    # 提取数据
    # 假设第一列是波长，从第二列开始是样本数据
    wavelengths = df.iloc[:, 0].values

    # 将所有样本数据组合成X矩阵
    # 挤压损伤：第2-101列
    squeeze_data = df.iloc[:, 1:101].values.T  # 转置使每行为一个样本
    # 跌落损伤：第102-201列
    drop_data = df.iloc[:, 101:201].values.T
    # 无损伤：第202-301列
    no_damage_data = df.iloc[:, 201:299].values.T

    # 合并数据
    X = np.vstack([squeeze_data, drop_data, no_damage_data])
    # 创建标签
    y = np.array([0] * 100 + [1] * 100 + [2] * 98)

    print(f"数据形状: {X.shape}")
    print(f"标签分布: 挤压损伤={np.sum(y == 0)}, 跌落损伤={np.sum(y == 1)}, 无损伤={np.sum(y == 2)}")

    # 图1：平均光谱曲线
    plt.figure(figsize=(12, 6))

    for class_id in range(3):
        mask = y == class_id
        avg_spectrum = np.mean(X[mask], axis=0)
        std_spectrum = np.std(X[mask], axis=0)

        class_names = ['挤压损伤', '跌落损伤', '无损伤']

        plt.plot(wavelengths, avg_spectrum, label=class_names[class_id], linewidth=2)
        plt.fill_between(
            wavelengths,
            avg_spectrum - std_spectrum,
            avg_spectrum + std_spectrum,
            alpha=0.2
        )

    plt.xlabel('波长 (nm)')
    plt.ylabel('平均反射率')
    plt.title('不同损伤类型的平均光谱')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, 'average_spectra.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # 图2：使用特征索引的平均光谱曲线
    plt.figure(figsize=(12, 6))

    for class_id in range(3):
        mask = y == class_id
        avg_spectrum = np.mean(X[mask], axis=0)
        std_spectrum = np.std(X[mask], axis=0)

        class_names = ['挤压损伤', '跌落损伤', '无损伤']
        plt.plot(range(len(avg_spectrum)), avg_spectrum, label=class_names[class_id])
        plt.fill_between(
            range(len(avg_spectrum)),
            avg_spectrum - std_spectrum,
            avg_spectrum + std_spectrum,
            alpha=0.2
        )

    plt.xlabel('特征索引')
    plt.ylabel('平均反射率')
    plt.title('不同损伤类型的平均光谱')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(output_dir, 'average_spectra_index.png'), dpi=300, bbox_inches='tight')
    plt.show()


    # 返回数据供后续使用
    return X, y, wavelengths


if __name__ == "__main__":
    file_path = "金桔光谱平均数据300.xlsx"
    X, y, wavelengths = visualize_spectral_data(file_path)

    # 打印一些统计信息
    print("\n统计信息:")
    for class_id in range(3):
        mask = y == class_id
        class_names = ['挤压损伤', '跌落损伤', '无损伤']
        avg_reflectance = np.mean(X[mask])
        std_reflectance = np.std(X[mask])
        print(f"{class_names[class_id]}: 平均反射率 = {avg_reflectance:.4f} ± {std_reflectance:.4f}")