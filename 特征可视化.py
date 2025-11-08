import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import os
from pylab import mpl

# 设置中文字体
mpl.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams['axes.unicode_minus'] = False


class SpectralCNN(nn.Module):

    def __init__(self, input_dim, num_classes=3):
        super(SpectralCNN, self).__init__()

        # 初始卷积层
        self.initial_conv = nn.Conv1d(in_channels=1, out_channels=2, kernel_size=30, stride=1, padding='same')

        # 残差块
        self.res_block = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=2, kernel_size=30, stride=1, padding='same'),
            nn.BatchNorm1d(2),
            nn.Conv1d(in_channels=2, out_channels=2, kernel_size=30, stride=1, padding='same'),
            nn.BatchNorm1d(2)
        )

        # 池化
        self.pool = nn.AvgPool1d(kernel_size=4, stride=4)

        # 全连接层
        conv_output_size = input_dim // 4
        self.bottleneck = nn.Linear(2 * conv_output_size, 64)
        self.fc = nn.Linear(64, 32)
        self.classifier = nn.Linear(32, num_classes)

        # 批归一化
        self.bn1 = nn.BatchNorm1d(2)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(32)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.initial_conv(x)
        x = self.bn1(x)

        identity = x
        x = self.res_block(x)
        x += identity

        x = self.pool(x)
        x = x.view(x.size(0), -1)

        x = self.bottleneck(x)
        x = self.bn2(x)
        x = self.fc(x)
        x = self.bn3(x)
        x = self.classifier(x)

        return x

    def extract_features(self, x):

        x = x.unsqueeze(1)
        x = self.initial_conv(x)
        x = self.bn1(x)

        identity = x
        x = self.res_block(x)
        x += identity

        x = self.pool(x)
        x = x.view(x.size(0), -1)

        x = self.bottleneck(x)
        x = self.bn2(x)
        features = self.fc(x)
        features = self.bn3(features)
        features = self.classifier(features)
        return features


def visualize_tsne(model_path='./model/best_model.pth',
                   data_dir='./data_8_1_1',
                   output_dir='./visualizations',
                   standardize=False,
                   perplexity=15,
                   n_iter=1000):
    """
    按类别可视化所有数据的t-SNE结果

    参数:
    model_path: 训练好的模型路径
    data_dir: 数据目录
    output_dir: 输出目录
    standardize: 是否标准化（与训练时保持一致）
    perplexity: t-SNE参数
    n_iter: t-SNE迭代次数
    """

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载所有数据
    print("加载数据...")
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    X_val = np.load(os.path.join(data_dir, 'X_val.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
    y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))

    # 合并数据
    X_all = np.vstack([X_train, X_val, X_test])
    y_all = np.hstack([y_train, y_val, y_test])

    print(f"总样本数: {len(X_all)} (训练集:{len(X_train)}, 验证集:{len(X_val)}, 测试集:{len(X_test)})")

    # 数据标准化
    if standardize:
        print("进行数据标准化...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        X_all = np.vstack([X_train_scaled, X_val_scaled, X_test_scaled])

    # 加载模型
    print("加载模型...")
    input_dim = X_all.shape[1]
    model = SpectralCNN(input_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 提取CNN特征
    print("提取CNN特征...")
    X_tensor = torch.FloatTensor(X_all).to(device)

    with torch.no_grad():
        features = []
        batch_size = 64
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            batch_features = model.extract_features(batch)
            features.append(batch_features.cpu().numpy())

    features = np.vstack(features)
    print(f"提取的特征维度: {features.shape}")

    # t-SNE降维
    print(f"进行t-SNE降维 (perplexity={perplexity})...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, n_iter=n_iter)
    features_tsne = tsne.fit_transform(features)

    # 定义颜色和标签
    class_names = ['挤压损伤', '跌落损伤', '无损伤']
    # colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # 红、青、蓝
    colors = ['#E74C3C', '#27AE60', '#3498DB']  # 柔和红、柔和绿、柔和蓝

    # 创建高质量可视化图
    plt.figure(figsize=(12, 10))

    for i, (name, color) in enumerate(zip(class_names, colors)):
        mask = y_all == i
        plt.scatter(features_tsne[mask, 0], features_tsne[mask, 1],
                    c=color, label=f'{name} ',
                    alpha=0.7, s=100, edgecolors='white', linewidth=1)

    plt.xlabel('t-SNE 维度 1', fontsize=14)
    plt.ylabel('t-SNE 维度 2', fontsize=14)
    plt.title('CNN特征t-SNE可视化', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, framealpha=0.95)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # 保存图片
    plt.savefig(os.path.join(output_dir, 'tsne_visualization.png'),
                dpi=300, bbox_inches='tight')
    plt.show()

    # 计算统计信息
    print("\n=== 统计分析 ===")
    print("\n各类别样本数：")
    for i, name in enumerate(class_names):
        count = np.sum(y_all == i)
        print(f"{name}: {count} 样本")

    # 计算类别中心和距离
    print("\n类别中心间距离：")
    centers = []
    for i in range(3):
        mask = y_all == i
        center = np.mean(features_tsne[mask], axis=0)
        centers.append(center)

    centers = np.array(centers)
    for i in range(3):
        for j in range(i + 1, 3):
            dist = np.linalg.norm(centers[i] - centers[j])
            print(f"{class_names[i]} - {class_names[j]}: {dist:.3f}")

    # 计算每个类别的分散度
    print("\n各类别分散度（标准差）：")
    for i, name in enumerate(class_names):
        mask = y_all == i
        std = np.std(features_tsne[mask], axis=0)
        print(f"{name}: X轴={std[0]:.3f}, Y轴={std[1]:.3f}")

    # 保存数据
    np.savez(os.path.join(output_dir, 'tsne_results.npz'),
             features=features,
             features_tsne=features_tsne,
             labels=y_all,
             class_names=class_names)

    print(f"\n结果已保存到: {output_dir}")

    return features_tsne, y_all


if __name__ == "__main__":
    # 执行可视化
    features_tsne, labels = visualize_tsne(
        model_path='./model/best_model.pth',
        data_dir='./data_8_1_1',
        output_dir='./visualizations',
        standardize=False,
        perplexity=24,
        n_iter=1000
    )