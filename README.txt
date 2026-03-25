Проект: Python-скрипты (MNIST / ARIMA / LSTM)

Содержимое
- MNIST.py: обучение простой CNN на датасете MNIST (PyTorch). Встроен резервный механизм загрузки данных, если стандартное скачивание MNIST недоступно.
- ARIMA.py: примеры ARIMA для временных рядов (statsmodels).
- birzha.py: пример прогнозирования цен (LSTM, PyTorch) с чтением данных из CSV или скачиванием через yfinance.

Запуск
1) Установить зависимости (минимально для MNIST):
   python -m pip install torch torchvision matplotlib

2) Запуск MNIST:
   python MNIST.py

Примечание
- Папка data/ и сгенерированные картинки/CSV намеренно не коммитятся (см. .gitignore).
