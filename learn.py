import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer, KNNImputer    
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import make_scorer, f1_score


from sklearn.model_selection import (
    train_test_split,
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    RepeatedStratifiedKFold,
    LeaveOneOut, cross_val_score, cross_validate
)

# Загружает экспериментальные спектральные данные из CSV-файла в длинном формате.
# Ожидается наличие колонок: 'substance', 'step', 'av_analyt_amp'.
def load_csv_data(filepath):
    """
    Загружает спектральные данные, где каждый спектр — это полный набор волновых чисел.
    Повторы wave_number означают разные спектры.
    """
    # Загрузка и очистка
    df = pd.read_csv(filepath, sep=';', decimal=',')
    df.columns = df.columns.str.strip()
    df['substance'] = df['substance'].astype(str).str.strip()
    
    # Выбираем нужные колонки
    df = df[['substance', 'step', 'av_analyt_amp']].copy()
    df.rename(columns={'step': 'wave_number', 'av_analyt_amp': 'amplitude'}, inplace=True)
    
    # Преобразуем в числа и удаляем пропуски
    df['wave_number'] = pd.to_numeric(df['wave_number'], errors='coerce')
    df = df.dropna(subset=['wave_number', 'amplitude']).reset_index(drop=True)
    
    # Сортировка
    df = df.sort_values(['substance', 'wave_number']).reset_index(drop=True)
    
    # КЛЮЧЕВОЕ ИЗМЕНЕНИЕ: присваиваем spectrum_id по порядку появления каждого wave_number
    # Каждый раз когда wave_number повторяется — это новый спектр
    df['spectrum_id'] = df.groupby(['substance', 'wave_number']).cumcount()
    
    # Преобразуем в широкий формат
    X_wide = df.pivot(index=['substance', 'spectrum_id'], columns='wave_number', values='amplitude')
    
    # Проверка на NaN
    nan_count = X_wide.isnull().sum().sum()
    if nan_count > 0:
        print(f"\n⚠ Обнаружено {nan_count} NaN значений!")
        print("Заполняем нулями...")
        X_wide = X_wide.fillna(0)
    
    X = X_wide.values
    y = X_wide.index.get_level_values('substance').values
    wavenumbers = X_wide.columns.values  # ← вот они!

    return X, y, wavenumbers

def generate_detailed_results(X, y, model_name='RF', cv_method='LOO', selected_wavenumbers=None):
    """
    Генерирует таблицу с детализацией по каждому объекту (LOOCV или StratifiedKFold и т.д.).
    Выводит также суммарную точность и сохраняет результаты в CSV.
    """
    # Выбор модели
    if model_name == 'RF':
        model = RandomForestClassifier(random_state=42, n_estimators=100)
    elif model_name == 'LR':
        model = LogisticRegression(max_iter=1000, random_state=42)
    else:
        raise ValueError("model_name должен быть 'RF' или 'LR'")

    # Создаём pipeline (без импьютинга, т.к. NaN нет)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', model)
    ])

    # Выбор метода CV
    if cv_method == 'LOO':
        cv = LeaveOneOut()
    elif cv_method == 'StratifiedKFold (k=3)':
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    elif cv_method == 'StratifiedKFold (k=5)':
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    elif cv_method == 'ShuffleSplit':
        cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=42)
    else:
        raise ValueError("Неизвестный cv_method")

    results = []
    correct_count = 0
    fold_number = 0  # <-- счётчик фолдов

    for train_idx, test_idx in cv.split(X, y):
        fold_number += 1  # увеличиваем номер фолда на каждой итерации

        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]

        pipe.fit(X_train, y_train)
        
        y_pred_all = pipe.predict(X_test)
        y_proba_all = pipe.predict_proba(X_test)
        y_true_all = y[test_idx]

        for i in range(len(test_idx)):
            y_true = y_true_all[i]
            y_pred = y_pred_all[i]
            y_proba = y_proba_all[i]
            confidence = y_proba.max()
            correct = (y_true == y_pred)
            if correct:
                correct_count += 1

            class_names = pipe.classes_
            proba_dict = dict(zip(class_names, y_proba))

            results.append({
                'Фолд': fold_number,                # <-- добавили номер фолда
                'Истинная метка': y_true,
                'Предсказанная метка': y_pred,
                'Вероятности': proba_dict,
                'Корректно?': '✓' if correct else '✗',
                'Уверенность, %': f"{confidence * 100:.1f}%"
            })

    # Создаём DataFrame
    df_results = pd.DataFrame(results)
    df_results.index = range(1, len(df_results) + 1)
    df_results.insert(0, '№', df_results.index)

    # Форматируем вероятности в строку
    df_results['Вероятности (строка)'] = df_results['Вероятности'].apply(
        lambda d: ", ".join([f"{k}: {v*100:.2f}%" for k, v in d.items()])
    )

    # Выводим таблицу
    print(df_results[['№', 'Фолд', 'Истинная метка', 'Предсказанная метка', 'Вероятности (строка)', 'Корректно?', 'Уверенность, %']])

    # Выводим суммарную точность
    total_accuracy = correct_count / len(y)
    print(f"\n{model_name} {cv_method} accuracy_inside_function_generate_detailed_results : {total_accuracy:.5f} ({total_accuracy * 100:.2f}%)")

    # Имя файла с учётом модели и CV метода
    safe_cv_name = cv_method.replace('(', '_').replace(')', '_').replace('=', '-')
    filename = f"classification_results_{model_name}_{safe_cv_name}.csv"

    # Сохраняем в файл
    df_results.to_csv(filename, index=False, encoding='utf-8')

    return df_results

# Загрузка данных (ваша функция)
X, y, wavenumbers = load_csv_data("long_format_2.csv")

# Отбор топ-10 информативных длин волн
selector = SelectKBest(score_func=f_classif, k=20)
X_selected = selector.fit_transform(X, y)

# Какие волновые числа отобраны?
selected_mask = selector.get_support()  # булев массив длины 68
selected_wavenumbers = wavenumbers[selected_mask]
X = X_selected  # Обновляем X на отобранные признаки
print("Отобраны следующие волновые числа:")
print(selected_wavenumbers)

# Визуализация спектров веществ
plt.figure(figsize=(12, 6))

# Определяем палитру цветов
colors = plt.cm.Paired(np.linspace(0, 1, len(np.unique(y))))

for i, substance in enumerate(np.unique(y)):
    indices = np.where(y == substance)[0]
    for idx in indices:
        plt.plot(selected_wavenumbers, X[idx], 
                label=f'{substance} (#{idx})', 
                marker='o',
                markersize=4,
                alpha=0.7,
                color=colors[i],
                linewidth=1.5)

plt.xlabel('Длина волны (cm⁻¹)', fontsize=12)
plt.ylabel('Амплитуда', fontsize=12)
plt.title('Спектры по веществам', fontsize=14, fontweight='bold')
plt.legend(loc='best', framealpha=0.9, fontsize=9)
plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.show()


# Pipeline (без импьютинга) # RF StratifiedKFold (k=3) 
pipe_rf = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(random_state=42, n_estimators=100))
])

pipe_lr = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

# StratifiedKFold
cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=5)

rf_scores = cross_val_score(pipe_rf, X, y, cv=cv, scoring='accuracy')
mean_accuracy = np.mean(rf_scores)
std_accuracy = np.std(rf_scores)
print(f"RF StratifiedKFold (k=3) accuracy: {mean_accuracy:.5f} (+/- {std_accuracy*2:.5f})")

cv_results = cross_validate(pipe_rf, X, y, cv=cv, 
                           scoring=['accuracy', 'f1_macro', 'precision_macro'],
                           return_train_score=True)
print("Accuracy по фолдам:", cv_results['test_accuracy'])
print("F1-macro по фолдам:", cv_results['test_f1_macro']) 
print("Precision-macro по фолдам:", cv_results['test_precision_macro'])
avg_scores = {
    k.replace("test_", ""): f"{np.mean(v):.3f}"  # Убираем "test_", округляем до 3 знаков
    for k, v in cv_results.items()
    if k.startswith('test_')  # Только тестовые метрики
}
print("Средние значения метрик на кросс-валидации:")
for metric, value in avg_scores.items():
    print(f"  {metric}: {value}")
print("Индексы тестовых фолдов:")
fold_indices = list(cv.split(X, y))  # преобразуем в список
for i, (train_idx, test_idx) in enumerate(fold_indices):
    print(f"Фолд {i+1}: {len(test_idx)} сэмплов, индексы: {test_idx}")

print("Accuracy: {:.2f} ± {:.2f}".format(
    cv_results['test_accuracy'].mean(),
    cv_results['test_accuracy'].std()
))

lr_scores = cross_val_score(pipe_lr, X, y, cv=cv, scoring='accuracy')

# Вызов функции
generate_detailed_results(X, y, model_name='RF', cv_method='StratifiedKFold (k=3)', selected_wavenumbers=selected_wavenumbers)

print(f"RF StratifiedKFold (k=3) accuracy: {rf_scores.mean():.5f} ({rf_scores.mean() * 100:.2f}%)")
print(f"LR StratifiedKFold (k=3) accuracy: {lr_scores.mean():.5f} ({lr_scores.mean() * 100:.2f}%)") 