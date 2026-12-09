# Apple Stock Forecast | Deep Learning

**Прогнозирование цены закрытия акций Apple (AAPL) на 5 торговых дней с помощью рекуррентных нейронных сетей.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Tesla%20T4-20BEFF?logo=kaggle&logoColor=white)
![Task](https://img.shields.io/badge/Task-Time%20Series-475569)
![Experiments](https://img.shields.io/badge/Experiments-27-0F766E)

[Открыть ноутбук](notebooks/apple_stock_forecast.ipynb) · [Результаты экспериментов](results/experiments_ranked.csv) · [Запуск проекта](#запуск-проекта) · [English summary](#english-summary)

## Ключевые результаты

| Исторические наблюдения | Эксперименты | Горизонт | Test MAPE |
| :---: | :---: | :---: | :---: |
| **10 468** | **27** | **5 дней** | **2,4151%** |

![Факт и прогноз на тестовой выборке](assets/forecast_zoom.png)

*Реальные и прогнозируемые цены на последних 80 точках тестирования, горизонты 1 и 5 торговых дней. График получен в исходном эксперименте.*

## О проекте

Цель — построить воспроизводимый ML-пайплайн для многошагового прогнозирования финансового временного ряда и проверить, дают ли рекуррентные сети преимущество над простым прогнозом последней известной цены.

Проект выполнен в рамках учебного исследования по прикладному искусственному интеллекту. Основное внимание уделено не только обучению моделей, но и корректному разделению данных, контролируемому подбору гиперпараметров и проверке качества на отложенной выборке.

### Что реализовано

- Разведочный анализ данных (EDA), проверка пропусков, дубликатов, аномалий и корректности OHLCV.
- Хронологическое разбиение, нормализация относительно последней известной цены и стандартизация объёма только по обучающим данным.
- RNN, LSTM, GRU, LSTM Encoder–Decoder и Seq2Seq; прямой многовыходный прогноз (Seq2Vec).
- 27 экспериментов: длина окна, число слоёв, скрытый размер, оптимизатор, learning rate, функция потерь, batch size, Dropout, BatchNorm и scheduler.
- Early stopping, сохранение лучшего checkpoint, выбор модели по Validation MAPE.
- Сравнение с naive baseline, оценка по каждому горизонту, повторный расчёт метрик из пар факт–прогноз и парный блочный bootstrap.

## Данные и методология

Источник: [Apple Stock Price from 1980–2021 (Kaggle)](https://www.kaggle.com/datasets/meetnagadia/apple-stock-price-from-19802021). Файл `AAPL.csv` фактически содержит данные с **12.12.1980 по 17.06.2022**.

Входные признаки: Close, Open, High, Low, Volume. Целевая переменная — Close. Date используется для сортировки; Adj Close не используется как целевая переменная.

| Выборка | Наблюдений | Период |
| --- | ---: | --- |
| Train (80%) | 8 374 | 1980-12-12 — 2014-02-25 |
| Validation (10%) | 1 047 | 2014-02-26 — 2018-04-23 |
| Test (10%) | 1 047 | 2018-04-24 — 2022-06-17 |

![Схема ML-пайплайна](assets/pipeline.svg)

Для каждого прогноза модель получает только доступную на тот момент историю. Целевые значения каждого окна находятся строго внутри соответствующей выборки. Все модели оцениваются на одинаковых датах и горизонтах. Проверено 1 043 тестовых точки формирования прогноза, по 5 значений на точку — **5 215 пар факт–прогноз на модель**.

## Сравнение моделей

Модели выбраны по Validation MAPE, а тестовая выборка используется для итоговой оценки. MAPE — средняя абсолютная процентная ошибка, а не процент правильных прогнозов.

| Модель | Val MAPE, % | Test MAPE, % | MAE, USD | RMSE, USD |
| --- | ---: | ---: | ---: | ---: |
| **LSTM Encoder–Decoder** | **1,7560** | **2,4151** | **2,3224** | **3,4885** |
| GRU | 1,7623 | 2,4156 | 2,3249 | 3,4983 |
| LSTM | 1,7596 | 2,4200 | 2,3257 | 3,4921 |
| RNN | 1,7633 | 2,4279 | 2,3350 | 3,5032 |
| Seq2Seq | 1,7573 | 2,4322 | 2,3334 | 3,4977 |
| Naive (last close) | 1,7794 | 2,4386 | 2,3434 | 3,5086 |

Лучший по валидации вариант — `combined_encoder_decoder`: окно 15 торговых дней, hidden size 32, один LSTM-слой в encoder и decoder, Adam, learning rate 0,001, MSE, batch size 64, Dropout 0,3. Лучшая эпоха — 5.

<details>
<summary>График обучения лучшей модели</summary>

![Кривые обучения Encoder–Decoder](assets/learning_curves.png)

</details>

### Ошибка в зависимости от горизонта

![MAPE по горизонту прогнозирования](assets/horizon_error.png)

У лучшей модели MAPE возрастает с 1,4801% на первом торговом шаге до 3,1984% на пятом.

### Проверка преимущества над baseline

Naive baseline предполагает, что будущая цена равна последней известной цене. Нейросеть снизила MAPE на **0,0234 процентного пункта** (около 0,96% относительно baseline).

Однако приближённый 95%-й интервал парного блочного bootstrap (5 000 повторов, блок 20 торговых дней) составил **[-0,0477; +0,0015] п.п.** и включает ноль. Поэтому устойчивое превосходство нейросети не подтверждено.

![Блочный bootstrap](assets/bootstrap_comparison.png)

Это исследовательский результат, а не торговая стратегия: близость прогнозируемых и реальных цен не гарантирует предсказание направления рынка или доходность. Данные исторические; прогноз за пределами набора относится к периоду после июня 2022 года.

<details>
<summary>Дополнительные визуализации</summary>

- [Полный тестовый период](assets/forecast_full.png)
- [Все 27 экспериментов](assets/validation_experiments.png)
- [Исторический прогноз на 5 следующих торговых шагов](assets/historical_forecast.png)

Все 26 графиков и результаты выполнения сохранены в [Jupyter Notebook](notebooks/apple_stock_forecast.ipynb).

</details>

## Технологии

| Область | Инструменты |
| --- | --- |
| Deep Learning | Python, PyTorch, RNN, LSTM, GRU |
| Data Science | NumPy, pandas, scikit-learn |
| Визуализация | Matplotlib, Seaborn |
| Эксперименты | Jupyter Notebook, Kaggle, NVIDIA Tesla T4 |
| Оценка | MAPE, MAE, MSE, RMSE, block bootstrap |

## Структура репозитория

```text
Apple_stock_forecast/
├── notebooks/
│   └── apple_stock_forecast.ipynb   # Полный эксперимент с результатами
├── assets/                          # Графики и схема пайплайна
├── results/                         # Таблицы из сохранённого запуска
├── data/
│   └── README.md                    # Источник и размещение данных
├── requirements.txt
├── .gitignore
└── README.md
```

## Запуск проекта

### В Kaggle (рекомендуемый вариант)

1. Скачайте [ноутбук](notebooks/apple_stock_forecast.ipynb) и импортируйте его в Kaggle Notebooks.
2. Через Add Input подключите [исходный датасет](https://www.kaggle.com/datasets/meetnagadia/apple-stock-price-from-19802021).
3. Включите GPU (например, Tesla T4) и выполните Run All. `QUICK_CHECK = False` запускает полный эксперимент.
4. Результаты, графики, истории обучения и checkpoints сохраняются в `/kaggle/working/lr5_variant12/`, итоговый ZIP — в рабочем каталоге.

### Локально (macOS / Linux / Windows)

```bash
git clone https://github.com/Vlad-gw/Apple_stock_forecast.git
cd Apple_stock_forecast
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

Скачайте `AAPL.csv` из Kaggle, положите в `data/`. Откройте `notebooks/apple_stock_forecast.ipynb` и в первой ячейке с кодом укажите абсолютный путь к CSV в `DATA_PATH` (вместо `None`). Выполните Run All. При отсутствии CUDA ноутбук использует CPU; полный запуск может занять больше времени.

Исходный эксперимент выполнен на Python 3.13.16, PyTorch 2.11.0+cu130, Tesla T4, seed 42. Версии остальных библиотек не зафиксированы в исходном запуске; `requirements.txt` содержит совместимые диапазоны, а не точный lockfile. Результаты могут немного отличаться в другой среде.

## Дальнейшее развитие

Walk-forward validation на нескольких периодах, повторные запуски с разными seed, сравнение с ARIMA/градиентным бустингом, прогнозирование доходностей и оценка направления движения. Эти расширения не входят в текущую реализацию.

## English summary

An end-to-end PyTorch research project for five-trading-day Apple stock closing-price forecasting. It compares recurrent architectures across 27 experiments on 10,468 historical observations using chronological splits, leakage-aware preprocessing and validation-based model selection.

The selected LSTM Encoder–Decoder achieved **2.4151% test MAPE** versus **2.4386%** for a last-close baseline. A paired block bootstrap confidence interval includes zero, so a robust improvement is not established. The notebook contains the complete workflow, saved outputs, and 26 figures. This is a historical research project, not a live forecasting service or trading strategy.

**Author:** [Vlad-gw](https://github.com/Vlad-gw)
