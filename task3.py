import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 主数据集加载与预处理
df = pd.read_csv('D:/code/PycharmProjects/PRML1/.venv/LSTM-Multivariate_pollution.csv')

# 时间索引处理
df['date'] = pd.to_datetime(df['date'])
df = df.set_index('date')
df = df[~df.index.duplicated(keep='first')]

# 缺失值填充与独热编码
target_col = 'pollution'
df[target_col] = df[target_col].fillna(df[target_col].mean())
df = pd.get_dummies(df, columns=['wnd_dir'], prefix='wnd_dir')
train_columns = df.columns.tolist()

# 数据归一化
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df)
target_scaler = MinMaxScaler(feature_range=(0, 1))
target_scaler.fit(df[[target_col]])

# 构造时序样本
def create_sequences(data, look_back=24, target_col_idx=0):
    X, y = [], []
    for i in range(look_back, len(data)):
        X.append(data[i-look_back:i, :])
        y.append(data[i, target_col_idx])
    return np.array(X), np.array(y)

look_back = 24
target_col_idx = df.columns.get_loc(target_col)
X, y = create_sequences(scaled_data, look_back, target_col_idx)

# 按时间拆分训练集与验证集
train_size = int(0.9 * len(X))
X_train, y_train = X[:train_size], y[:train_size]
X_val, y_val = X[train_size:], y[train_size:]

# 构建并训练最优超参模型
model = Sequential()
model.add(LSTM(units=96, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.1))
model.add(LSTM(units=32, return_sequences=False))
model.add(Dropout(0.1))
model.add(Dense(units=1))

model.compile(optimizer=Adam(learning_rate=0.005), loss='mean_squared_error')
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=50,
    validation_data=(X_val, y_val),
    callbacks=[early_stop],
    verbose=1
)

# 独立测试集加载与预处理
df_test = pd.read_csv('D:/code/PycharmProjects/PRML1/.venv/pollution_test_data1.csv')

# 测试集特征对齐（独热编码+列顺序匹配）
df_test = pd.get_dummies(df_test, columns=['wnd_dir'], prefix='wnd_dir')
for col in train_columns:
    if col not in df_test.columns:
        df_test[col] = 0
df_test = df_test[train_columns]

# 测试集归一化
scaled_test = scaler.transform(df_test)

# 构造测试集时序样本
train_last_part = scaled_data[- (look_back - 1):, :]
test_combined = np.vstack([train_last_part, scaled_test])
X_test, y_test = create_sequences(test_combined, look_back, target_col_idx)

# 模型评估与可视化
# 训练损失曲线
plt.figure(figsize=(12, 6))
plt.plot(history.history['loss'], label='训练损失')
plt.plot(history.history['val_loss'], label='验证损失')
plt.title('LSTM模型训练损失曲线', fontsize=14)
plt.xlabel('训练轮次', fontsize=12)
plt.ylabel('均方误差 (MSE)', fontsize=12)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('D:/code/PycharmProjects/PRML1/.venv/training_loss.png', dpi=300, bbox_inches='tight')
plt.close()
print("=== 训练损失曲线已保存 ===")

# 预测与反归一化
y_train_pred = model.predict(X_train, verbose=0)
y_test_pred = model.predict(X_test, verbose=0)

y_train_true = target_scaler.inverse_transform(y_train.reshape(-1, 1))
y_train_pred = target_scaler.inverse_transform(y_train_pred)
y_test_true = target_scaler.inverse_transform(y_test.reshape(-1, 1))
y_test_pred = target_scaler.inverse_transform(y_test_pred)

# 误差指标计算
def calculate_metrics(true, pred):
    mae = mean_absolute_error(true, pred)
    mse = mean_squared_error(true, pred)
    rmse = np.sqrt(mse)
    return mae, mse, rmse

train_mae, train_mse, train_rmse = calculate_metrics(y_train_true, y_train_pred)
test_mae, test_mse, test_rmse = calculate_metrics(y_test_true, y_test_pred)

print("\n=== 模型误差指标 ===")
print(f"训练集 - MAE: {train_mae:.2f}, RMSE: {train_rmse:.2f}")
print(f"测试集 - MAE: {test_mae:.2f}, RMSE: {test_rmse:.2f}")

# 测试集预测对比图
plt.figure(figsize=(15, 7))
plt.plot(y_test_true, label='真实PM2.5浓度', color='blue', linewidth=2)
plt.plot(y_test_pred, label='预测PM2.5浓度', color='red', linewidth=1.5, linestyle='--')
plt.title('LSTM模型新测试集预测结果', fontsize=14)
plt.xlabel('时间步（小时）', fontsize=12)
plt.ylabel('PM2.5浓度（μg/m³）', fontsize=12)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('D:/code/PycharmProjects/PRML1/.venv/test_prediction.png', dpi=300, bbox_inches='tight')
plt.close()
print("=== 新测试集预测对比图已保存 ===")

# 新测试集真实值vs预测值散点图
plt.figure(figsize=(10, 8))
plt.scatter(y_test_true, y_test_pred, alpha=0.5, color='green')
plt.plot([y_test_true.min(), y_test_true.max()], [y_test_true.min(), y_test_true.max()],
         'r--', label='理想预测线（y=x）')
plt.title('PM2.5真实值vs预测值（新测试集）', fontsize=14)
plt.xlabel('真实值（μg/m³）', fontsize=12)
plt.ylabel('预测值（μg/m³）', fontsize=12)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('D:/code/PycharmProjects/PRML1/.venv/true_vs_pred_scatter.png', dpi=300, bbox_inches='tight')
plt.close()
print("=== 新测试集真实值vs预测值散点图已保存 ===")