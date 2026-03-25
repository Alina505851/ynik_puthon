# =========================
# 1. Импорт библиотек
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import time
from pathlib import Path

sns.set_style("darkgrid")

# =========================
# 2. Загрузка данных
# =========================
csv_path = Path(__file__).resolve().parent / "AMZN_2006-01-01_to_2018-01-01.csv"

if not csv_path.exists():
    print("CSV не найден, пробую скачать AMZN через yfinance...")
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(
            "Файл данных не найден, и библиотека yfinance не установлена. "
            "Установи её командой: python -m pip install yfinance"
        ) from exc

    downloaded = yf.download(
        "AMZN",
        start="2006-01-01",
        end="2018-01-01",
        auto_adjust=False,
        progress=False
    )

    if downloaded.empty:
        raise RuntimeError(
            "Не удалось скачать данные AMZN. Проверь интернет-соединение и попробуй снова."
        )

    downloaded.reset_index().to_csv(csv_path, index=False)
    print(f"Данные сохранены в: {csv_path}")

df = pd.read_csv(csv_path)

# yfinance может сохранить дополнительную строку с тикером (например, "AMZN").
# Приводим ключевые поля к нужным типам и отбрасываем нечисловые/пустые строки.
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
df = df.dropna(subset=['Date', 'Close']).reset_index(drop=True)
df = df.sort_values('Date')

# берём только Close
data = df[['Close']].copy()
data = data.dropna(subset=['Close']).reset_index(drop=True)

# =========================
# 3. Нормализация
# =========================
lookback = 20
test_ratio = 0.2

seq_count = len(data) - lookback
test_size = int(np.round(test_ratio * seq_count))
train_size = seq_count - test_size

train_end_idx = train_size + lookback

scaler = MinMaxScaler(feature_range=(-1, 1))
scaler.fit(data.iloc[:train_end_idx][['Close']])
data['Close'] = scaler.transform(data[['Close']])

# =========================
# 4. Формирование последовательностей
# =========================
def split_data(stock, lookback):
    data_raw = stock.to_numpy()
    data = []

    for i in range(len(data_raw) - lookback):
        data.append(data_raw[i:i + lookback])

    data = np.array(data)

    test_size = int(np.round(test_ratio * data.shape[0]))
    train_size = data.shape[0] - test_size

    x_train = data[:train_size, :-1, :]
    y_train = data[:train_size, -1, :]

    x_test = data[train_size:, :-1, :]
    y_test = data[train_size:, -1, :]

    return x_train, y_train, x_test, y_test


x_train, y_train, x_test, y_test = split_data(data, lookback)

# =========================
# 5. Перевод в тензоры
# =========================
x_train = torch.from_numpy(x_train).float()
x_test = torch.from_numpy(x_test).float()

y_train = torch.from_numpy(y_train).float()
y_test = torch.from_numpy(y_test).float()

# =========================
# 6. Параметры модели
# =========================
input_dim = 1
hidden_dim = 64
num_layers = 2
output_dim = 1
num_epochs = 100
learning_rate = 0.001

# =========================
# 7. LSTM модель
# =========================
class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(LSTM, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_dim,
            device=x.device,
            dtype=x.dtype
        )
        c0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_dim,
            device=x.device,
            dtype=x.dtype
        )

        out, _ = self.lstm(x, (h0.detach(), c0.detach()))
        out = self.fc(out[:, -1, :])

        return out


# =========================
# 8. Инициализация
# =========================
model = LSTM(input_dim, hidden_dim, num_layers, output_dim)

criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# =========================
# 9. Обучение
# =========================
hist = np.zeros(num_epochs)

start_time = time.time()

for epoch in range(num_epochs):
    model.train()

    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()

    # стабилизация
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()

    hist[epoch] = loss.item()

    if epoch % 10 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.6f}")

training_time = time.time() - start_time
print(f"Training time: {training_time:.2f} seconds")

# =========================
# 10. Предсказания
# =========================
model.eval()

with torch.no_grad():
    train_pred = model(x_train)
    test_pred = model(x_test)

# обратно в numpy
train_pred = train_pred.detach().numpy()
test_pred = test_pred.detach().numpy()

y_train_np = y_train.detach().numpy()
y_test_np = y_test.detach().numpy()

# inverse scaling
train_pred = scaler.inverse_transform(train_pred)
y_train_np = scaler.inverse_transform(y_train_np)

test_pred = scaler.inverse_transform(test_pred)
y_test_np = scaler.inverse_transform(y_test_np)

# =========================
# 11. Визуализация
# =========================
fig = plt.figure(figsize=(12, 6))
fig.subplots_adjust(hspace=0.3, wspace=0.3)

# --- Train ---
plt.subplot(2, 2, 1)
sns.lineplot(data=y_train_np.flatten(), label='Real')
sns.lineplot(data=train_pred.flatten(), label='Train Pred')
plt.title("Train: Real vs Predicted")

# --- Test ---
plt.subplot(2, 2, 2)
sns.lineplot(data=y_test_np.flatten(), label='Real')
sns.lineplot(data=test_pred.flatten(), label='Test Pred')
plt.title("Test: Real vs Predicted")

# --- Loss ---
plt.subplot(2, 1, 2)
sns.lineplot(data=hist)
plt.title("Training Loss")

plot_path = Path(__file__).resolve().parent / "birzha_result.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"График сохранён в: {plot_path}")