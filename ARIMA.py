import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.arima.model import ARIMA

# ===== Задание 1 =====
www = pd.read_csv("https://raw.githubusercontent.com/selva86/datasets/master/wwwusage.csv")

# график основной величины
plt.figure(figsize=(10, 4))
plt.plot(www["x"])
plt.title("wwwusage")
plt.xlabel("Index")
plt.ylabel("x")
plt.grid(True)
plt.tight_layout()
plt.savefig("wwwusage_series.png", dpi=150, bbox_inches="tight")
plt.show()

# график автокорреляции
fig1, ax1 = plt.subplots(figsize=(10, 4))
plot_acf(www["x"], lags=40, ax=ax1)
plt.title("ACF - wwwusage")
plt.tight_layout()
plt.savefig("wwwusage_acf.png", dpi=150, bbox_inches="tight")
plt.show()

# ARIMA(1,1,2)
model_www = ARIMA(www["x"], order=(1, 1, 2))
result_www = model_www.fit()
print(result_www.summary())


# ===== Задание 2 =====
air = pd.read_csv("https://raw.githubusercontent.com/selva86/datasets/master/AirPassengers.csv")

# график колонки value
plt.figure(figsize=(10, 4))
plt.plot(air["value"])
plt.title("AirPassengers")
plt.xlabel("Index")
plt.ylabel("value")
plt.grid(True)
plt.tight_layout()
plt.savefig("airpassengers_series.png", dpi=150, bbox_inches="tight")
plt.show()

# график автокорреляции
fig2, ax2 = plt.subplots(figsize=(10, 4))
plot_acf(air["value"], lags=40, ax=ax2)
plt.title("ACF - AirPassengers")
plt.tight_layout()
plt.savefig("airpassengers_acf.png", dpi=150, bbox_inches="tight")
plt.show()

# ARIMA(2,1,2)
model_air = ARIMA(air["value"], order=(2, 1, 2))
result_air = model_air.fit()
print(result_air.summary())