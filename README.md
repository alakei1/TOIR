# TOIR — Time Series Outlier and Anomaly Detection

Проект для обнаружения аномалий во временных рядах с комбинацией Isolation Forest и LSTM-модели.

## Возможности

- Предобработка табличных временных рядов
- Разделение данных на обучающую и тестовую выборки
- Автоматическая разметка аномалий для Isolation Forest
- Ансамблевое предсказание LSTM и Isolation Forest
- Построение графиков и сохранение результатов

## Стек

- Python
- pandas и NumPy
- scikit-learn
- TensorFlow/Keras
- Matplotlib и Seaborn

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ожидаемый входной CSV-файл располагается по пути:

```text
data/raw/sensor_data.csv
```

Текущая логика временных меток рассчитывает на колонку с названием `Дата`.

## Запуск

Обучение и первичный анализ:

```bash
python main.py
```

Предсказание на новом файле:

```bash
python predict.py --input data/raw/sensor_data.csv
```

## Структура

- `main.py` — обучение и визуализация результатов
- `predict.py` — загрузка сохранённых моделей и предсказание
- `utils/preprocessing.py` — подготовка данных
- `utils/models.py` — обучение и применение моделей
- `utils/visualization.py` — построение графиков
- `data/` — исходные данные
- `results/` — сохранённые графики и отчёты