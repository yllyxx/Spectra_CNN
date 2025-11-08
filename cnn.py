import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import time
from sklearn.preprocessing import StandardScaler
from pylab import mpl

mpl.rcParams["font.sans-serif"] = ["SimHei"]
import math

# seed = 1111
# seed = 1358
# seed = 1953
seed = 1229
random.seed(seed)                        # Python 随机模块
np.random.seed(seed)                     # NumPy
torch.manual_seed(seed)                  # CPU
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)     # 所有 GPU
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class SpectralCNN(nn.Module):
    """
    针对线性偏向的光谱数据优化的简化模型
    结合了简单的卷积特征提取和线性分类器的优势
    添加了一个ResNet风格的残差块
    """

    def __init__(self, input_dim, num_classes=3):
        super(SpectralCNN, self).__init__()

        # 初始卷积层
        self.initial_conv = nn.Conv1d(in_channels=1, out_channels=2, kernel_size=30, stride=1, padding='same')

        # 残差块
        self.res_block = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=2, kernel_size=30, stride=1, padding='same'),
            nn.BatchNorm1d(2),
            # nn.ReLU(),
            nn.Conv1d(in_channels=2, out_channels=2, kernel_size=30, stride=1, padding='same'),
            # nn.ReLU(),
            nn.BatchNorm1d(2)
        )

        # ReLU激活和池化
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool1d(kernel_size=4, stride=4)  # 使用平均池化保留更多信息

        # 计算卷积后的输出大小
        conv_output_size = input_dim // 4  # 使用stride=4的平均池化

        # 添加一个线性瓶颈层来降维，模拟降维
        self.bottleneck = nn.Linear(2 * conv_output_size, 64)
        self.fc = nn.Linear(64,32)
        # 线性分类器
        self.classifier = nn.Linear(32, num_classes)
        # self.classifier = nn.Linear(64, num_classes)
        self.bn1 = nn.BatchNorm1d(2)
        # 批归一化，帮助模型学习更稳定
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(32)
        # 正则化，避免过拟合（用处不大）
        # self.dropout1 = nn.Dropout(0.5)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # 输入层处理
        x = x.unsqueeze(1)  # 添加通道维度 [batch_size, 1, input_dim]

        # 初始卷积
        x = self.initial_conv(x)
        # x = self.relu(x)
        x = self.bn1(x)
        # # 残差块
        identity = x
        x = self.res_block(x)
        x += identity  # 添加残差连接

        # x = self.relu(x)

        # 池化
        x = self.pool(x)


        # 展平
        x = x.view(x.size(0), -1)

        # 瓶颈层，模拟线性降维
        x = self.bottleneck(x)
        x = self.bn2(x)
        x = self.fc(x)
        x = self.bn3(x)
        # x = F.relu(x)

        # x = self.dropout(x)

        # 线性分类
        x = self.classifier(x)

        return x


# 数据增强（效果差）
def add_noise_to_spectra(spectra, noise_level=0.001):
    """为光谱数据添加高斯噪声"""
    noise = torch.randn_like(spectra) * noise_level
    return spectra + noise


def train_spectral_cnn(data_dir='./data_8_1_1', output_dir='./model', batch_size=32, epochs=300,
                       learning_rate=0.001, device=None, standardize=False):
    """
    训练光谱CNN模型，使用训练集、验证集和测试集

    参数:
    data_dir: 数据目录
    output_dir: 模型输出目录
    batch_size: 批次大小
    epochs: 训练轮次
    learning_rate: 学习率
    device: 训练设备
    standardize: 是否标准化数据
    返回:
    训练好的模型和训练历史
    """

    def init_weights(m):# Xavier/Glorot初始化
        if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 设置设备
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载数据
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    X_val = np.load(os.path.join(data_dir, 'X_val.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
    y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))

    print(f"数据集大小: 训练集={X_train.shape[0]}样本, 验证集={X_val.shape[0]}样本, 测试集={X_test.shape[0]}样本")

    # 数据标准化处理
    if standardize:
        print("进行数据标准化...")
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        # 使用训练集的统计数据来转换验证集和测试集
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

    # 转换为PyTorch张量
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.LongTensor(y_val)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)

    # 创建数据加载器
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # 创建模型
    input_dim = X_train.shape[1]
    model = SpectralCNN(input_dim).to(device)
    model.apply(init_weights)
    print(model)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=15, verbose=True)

    # 训练历史记录
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'test_loss': [], 'test_acc': []
    }

    # 早停参数
    best_val_accuracy = 0.0

    patience = 20
    patience_counter = 0
    best_model_path = os.path.join(output_dir, 'best_model.pth')

    # 开始训练
    print("开始训练...")
    start_time = time.time()

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0

        for inputs, targets in train_loader:
            # 添加数据增强（没啥用）
            # inputs = add_noise_to_spectra(inputs)
            inputs, targets = inputs.to(device), targets.to(device)

            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 统计
            train_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += targets.size(0)
            correct_train += (predicted == targets).sum().item()

        avg_train_loss = train_loss / total_train
        train_accuracy = correct_train / total_train

        # 验证阶段
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)

                # 前向传播
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                # 统计
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += targets.size(0)
                correct_val += (predicted == targets).sum().item()

        avg_val_loss = val_loss / total_val
        val_accuracy = correct_val / total_val

        # 测试阶段 (便于查看最终结果，不用于模型选择)
        test_loss = 0.0
        correct_test = 0
        total_test = 0

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)

                # 前向传播
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                # 统计
                test_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_test += targets.size(0)
                correct_test += (predicted == targets).sum().item()

        avg_test_loss = test_loss / total_test
        test_accuracy = correct_test / total_test

        # 更新学习率 - 使用验证集损失
        scheduler.step(avg_val_loss)

        # 记录历史
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_accuracy)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_accuracy)
        history['test_loss'].append(avg_test_loss)
        history['test_acc'].append(test_accuracy)

        # 打印进度
        print(f"Epoch {epoch + 1}/{epochs} - "
              f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.4f}, "
              f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.4f}, "
              f"Test Loss: {avg_test_loss:.4f}, Test Acc: {test_accuracy:.4f}")

        # 早停检查
        is_better_model = False

        # 基于验证集准确率的模型选择
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            is_better_model = True
            print(f"新的最佳验证准确率: {best_val_accuracy:.4f}")


        if is_better_model:
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), best_model_path)
            print(f"模型已保存到 {best_model_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停: {patience} 轮验证性能没有改善")
                break

    training_time = time.time() - start_time
    print(f"训练完成，总用时: {training_time:.2f} 秒")

    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path))

    # 最终评估测试集
    model.eval()
    all_preds = []
    all_targets = []
    final_test_loss = 0.0
    correct_test = 0
    total_test = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 统计
            final_test_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_test += targets.size(0)
            correct_test += (predicted == targets).sum().item()

            # 收集预测和真实标签
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    final_test_accuracy = correct_test / total_test
    final_avg_test_loss = final_test_loss / total_test
    print(f"最终测试集评估 - Loss: {final_avg_test_loss:.4f}, Accuracy: {final_test_accuracy:.4f}")


    # 计算混淆矩阵
    cm = confusion_matrix(all_targets, all_preds)
    class_names = ['挤压损伤', '跌落损伤', '无损伤']

    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('预测')
    plt.ylabel('真实')
    plt.title('混淆矩阵')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')

    # 打印分类报告
    report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)
    print("分类报告:")
    print(report)

    # 保存分类报告到文本文件
    with open(os.path.join(output_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)

    # 保存模型的完整参数
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'input_dim': input_dim,
        'history': history,
        'test_accuracy': final_test_accuracy
    }, os.path.join(output_dir, 'model_checkpoint.pth'))

    return model, history


if __name__ == "__main__":
    model, history = train_spectral_cnn()