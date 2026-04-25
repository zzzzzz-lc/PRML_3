import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import keras_tuner as kt
import warnings

warnings.filterwarnings('ignore')

# 加载训练集
df_train = pd.read_csv('D:/code/PycharmProjects/PRML1/.venv/LSTM-Multivariate_pollution.csv')

df_train['date'] = pd.to_datetime(df_train['date'])
df_train = df_train.set_index('date')
df_train = df_train[~df_train.index.duplicated(keep='first')]

# 预处理
target_col = 'pollution'
df_train[target_col] = df_train[target_col].fillna(df_train[target_col].mean())
df_train = pd.get_dummies(df_train, columns=['wnd_dir'], prefix='wnd_dir')
train_columns = df_train.columns.tolist()

# 构造训练/验证数据
def prepare_train_data(look_back):
    scaler = MinMaxScaler()
    scaled_train = scaler.fit_transform(df_train)

    target_scaler = MinMaxScaler()
    target_scaler.fit(df_train[[target_col]])

    target_idx = df_train.columns.get_loc(target_col)
    X, y = [], []
    for i in range(look_back, len(scaled_train)):
        X.append(scaled_train[i - look_back:i, :])
        y.append(scaled_train[i, target_idx])
    X, y = np.array(X), np.array(y)

    train_size = int(0.9 * len(X))
    return X[:train_size], y[:train_size], X[train_size:], y[train_size:], scaler, target_scaler

# 超参数搜索模型
def build_model(hp):
    model = Sequential()
    units1 = hp.Int('units1', min_value=32, max_value=128, step=32)
    add_lstm2 = hp.Boolean('add_lstm2')
    dropout = hp.Float('dropout', min_value=0.1, max_value=0.5, step=0.1)
    lr = hp.Choice('learning_rate', values=[1e-4, 5e-4, 1e-3, 5e-3])
    model.add(LSTM(units1, return_sequences=add_lstm2, input_shape=(None, df_train.shape[1])))
    model.add(Dropout(dropout))

    if add_lstm2:
        units2 = hp.Int('units2', 32, 96, 32)
        model.add(LSTM(units2, return_sequences=False))
        model.add(Dropout(dropout))

    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=lr), loss='mse')
    return model

# 开始搜索
look_back = 24
X_train, y_train, X_val, y_val, _, _ = prepare_train_data(look_back)

tuner = kt.Hyperband(
    build_model,
    objective='val_loss',
    max_epochs=30,
    factor=3,
    directory='lstm_tuning',
    project_name='pm25',
    overwrite=True
)

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

print("=== 开始超参数搜索 ===")
tuner.search(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_val, y_val), callbacks=[early_stop])

# ====================== 输出最佳参数 ======================
best_hps = tuner.get_best_hyperparameters(1)[0]
print("\n=== 最优超参数 ===")
print(f"第一层LSTM单元数: {best_hps.get('units1')}")
print(f"是否添加第二层LSTM: {best_hps.get('add_lstm2')}")
if best_hps.get('add_lstm2'):
    print(f"第二层LSTM单元数: {best_hps.get('units2')}")
print(f"Dropout率: {best_hps.get('dropout')}")
print(f"学习率: {best_hps.get('learning_rate')}")