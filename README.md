# Прогнозирование отклика клиентов на банковский депозит (Кейс 3)

Проект по дисциплине «Проектный практикум — 1» (УрФУ / Нетология).
**Команда 15:** Фигероа Кабрера Ренсо (PM / DA / ML)

## Описание задачи
Бинарная классификация клиентов банка (датасет UCI Bank Marketing, ID 222, 45 211 записей) для прогнозирования оформления срочного депозита (`y = yes/no`).

## Ключевые этапы решения
1. **EDA и предотвращение утечки данных (Data Leakage):** удалён признак `duration` (длительность звонка неизвестна до совершения вызова).
2. **Feature Engineering:** созданы признаки `was_contacted_before`, `has_any_loan`, `balance_to_age`, `campaign_intensity`.
3. **Пайплайн без утечек:** весь препроцессинг (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) объединён в `ColumnTransformer` и `Pipeline`.
4. **Валидация и модели:** 5-Fold `StratifiedKFold`, сравнение `DummyClassifier`, `LogisticRegression`, `RandomForest` и `HistGradientBoostingClassifier`.
5. **Оптимизация гиперпараметров:** `GridSearchCV` и байесовская оптимизация `Optuna` (итоговый **ROC-AUC на Test = 0.8051**).

## Как воспроизвести код
1. Откройте ноутбук [`case3_bank_marketing.ipynb`](case3_bank_marketing.ipynb) в Google Colab или Jupyter Notebook.
2. Запустите все ячейки по порядку (`Runtime -> Run all`). Датасет загружается автоматически из UCI ML Repository.
