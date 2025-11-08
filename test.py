import torch
import torch.nn as nn
import numpy as np
import os
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from pylab import mpl
mpl.rcParams["font.sans-serif"] = ["SimHei"]

class SpectralCNN(nn.Module):
    """
    针对线性偏向的光谱数据优化的简化模型
    残差块
    """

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

        # ReLU激活和池化
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool1d(kernel_size=4, stride=4)

        # 计算卷积后的输出大小
        conv_output_size = input_dim // 4

        # 添加一个线性瓶颈层来降维
        self.bottleneck = nn.Linear(2 * conv_output_size, 64)
        self.fc = nn.Linear(64, 32)
        # 线性分类器
        self.classifier = nn.Linear(32, num_classes)

        self.bn1 = nn.BatchNorm1d(2)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(32)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # 输入层处理
        x = x.unsqueeze(1)  # 添加通道维度 [batch_size, 1, input_dim]

        # 初始卷积
        x = self.initial_conv(x)
        x = self.bn1(x)

        # 残差块
        identity = x
        x = self.res_block(x)
        x += identity  # 添加残差连接

        # 池化
        x = self.pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 瓶颈层
        x = self.bottleneck(x)
        x = self.bn2(x)
        x = self.fc(x)
        x = self.bn3(x)

        # 线性分类
        x = self.classifier(x)

        return x


def test_model(model_path='model/best_model.pth',
               data_dir='./data_8_1_1',
               standardize=False,
               device=None):
    """
    测试训练好的模型

    参数:
    model_path: 模型文件路径
    data_dir: 数据目录
    standardize: 是否标准化数据（效果差不多）
    device: 测试设备
    """

    # 设置设备
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载测试数据
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'))

    print(f"测试集大小: {X_test.shape[0]} 样本")

    # 数据标准化处理
    if standardize:
        print("进行数据标准化...")
        X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
        scaler = StandardScaler()
        scaler.fit(X_train)
        X_test = scaler.transform(X_test)

    # 获取输入维度
    input_dim = X_test.shape[1]

    # 创建模型
    model = SpectralCNN(input_dim).to(device)

    # 加载模型权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("模型加载成功！")

    # 转换数据为张量
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    y_test_tensor = torch.LongTensor(y_test).to(device)

    # 进行预测
    print("正在进行预测...")
    with torch.no_grad():
        outputs = model(X_test_tensor)
        _, predicted = torch.max(outputs, 1)

    # 将预测结果转回CPU
    y_pred = predicted.cpu().numpy()
    y_true = y_test_tensor.cpu().numpy()

    # 计算准确率
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\n测试准确率: {accuracy:.4f}")

    # 类别名称
    class_names = ['挤压损伤', '跌落损伤', '无损伤']

    # 打印分类报告
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'混淆矩阵 (准确率: {accuracy:.4f})')
    plt.tight_layout()
    # plt.savefig('test_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 返回预测结果
    return y_pred, accuracy


def predict_single_sample(model_path, sample_data, standardize=False, device=None):
    """
    预测单个样本

    参数:
    model_path: 模型文件路径
    sample_data: 单个样本数据 (numpy array, shape: (input_dim,))
    standardize: 是否标准化
    device: 设备

    返回:
    predicted_class: 预测类别索引
    predicted_name: 预测类别名称
    probabilities: 各类别概率
    """

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 确保输入是numpy数组
    if not isinstance(sample_data, np.ndarray):
        sample_data = np.array(sample_data)

    # 获取输入维度
    input_dim = sample_data.shape[0]

    # 创建并加载模型
    model = SpectralCNN(input_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 如果需要标准化，这里应该使用训练时的scaler
    if standardize:
        # 注意：实际应用中应该加载保存的scaler参数
        print("警告：单样本预测的标准化需要使用训练时的scaler参数")

    # 转换为张量并添加batch维度
    sample_tensor = torch.FloatTensor(sample_data).unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        output = model(sample_tensor)
        probabilities = torch.softmax(output, dim=1)
        _, predicted = torch.max(output, 1)

    # 类别名称
    class_names = ['挤压损伤', '跌落损伤', '无损伤']

    predicted_class = predicted.item()
    predicted_name = class_names[predicted_class]
    probs = probabilities[0].cpu().numpy()

    print(f"预测结果: {predicted_name}")
    print("各类别概率:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {probs[i]:.4f}")

    return predicted_class, predicted_name, probs


if __name__ == "__main__":

    # 测试模型（根据训练时的设置调整standardize参数）
    predictions, test_accuracy = test_model(
        model_path='model/best_model.pth',
        data_dir='data_8_1_1',
        standardize=False
    )


    # # 加载单个测试样本
    # X_test = np.load('./data_8_1_1/X_test.npy')
    # sample = X_test[0]  # 取第一个样本
    #
    # pred_class, pred_name, probs = predict_single_sample(
    #     model_path='./model/best_model.pth',
    #     sample_data=sample,
    #     standardize=False
    # )