import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, LeaveOneOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
import time
from tabulate import tabulate
import sys
from collections import Counter


def format_probabilities(probas_row, model_classes, all_class_names):
    """
    Безопасно форматирует вероятности даже если модель видела только 1 класс
    """
    # Проверяем размер и дополняем нулями если нужно
    if len(probas_row) != len(model_classes):
        # Модель видела только один класс - остальные вероятности = 0
        extended_probas = np.zeros(len(model_classes))
        valid_indices = np.isin(model_classes, probas_row.nonzero()[0])
        extended_probas[valid_indices] = probas_row
        probas_row = extended_probas
    
    probs_dict = {model_classes[j]: probas_row[j] for j in range(len(model_classes))}
    
    result = []
    for class_name in all_class_names:
        if class_name in probs_dict:
            result.append(f"{class_name}: {probs_dict[class_name]*100:.1f}%")
        else:
            result.append(f"{class_name}: -")
    return ", ".join(result)



# # Использование:
# for i in range(len(X_test)):
#     probs_str = format_probabilities(probas[i], clf_rf.classes_, class_names)
#     print(f"Вероятности: {probs_str}")

def print_model_probabilities(model_name, probas, predictions, true_labels, model_classes, class_names, n=5):
    """Универсальная функция для вывода вероятностей любой модели"""
    print(f"Вероятностные предсказания ({model_name}) для {min(n, len(true_labels))} спектров:\n")
    
    n_samples = min(n, len(true_labels))
    for i in range(n_samples):
        probs_str = format_probabilities(probas[i], model_classes, class_names)
        print(f"№{i+1}")
        print(f"  Истинная метка: {true_labels[i]}")
        print(f"  Предсказанная метка: {predictions[i]}")
        print(f"  Вероятности: {probs_str}\n")


def generate_model_comparison_tables(
    y_test, y_pred_rf, y_pred_logreg,
    class_names, 
    report_rf, report_logreg
):
    # Метрики
    acc_rf = accuracy_score(y_test, y_pred_rf) * 100
    acc_logreg = accuracy_score(y_test, y_pred_logreg) * 100

    prec_rf = report_rf['weighted avg']['precision'] * 100
    prec_logreg = report_logreg['weighted avg']['precision'] * 100

    rec_rf = report_rf['weighted avg']['recall'] * 100
    rec_logreg = report_logreg['weighted avg']['recall'] * 100

    f1_rf = report_rf['weighted avg']['f1-score'] * 100
    f1_logreg = report_logreg['weighted avg']['f1-score'] * 100

    # Таблица 1
    table1_data = [
        ["Accuracy (общая точность), %", f"{acc_rf:.3f}", f"{acc_logreg:.3f}"],
        ["Precision (средняя), %", f"{prec_rf:.3f}", f"{prec_logreg:.3f}"],
        ["Recall (средняя), %", f"{rec_rf:.3f}", f"{rec_logreg:.3f}"],
        ["F1-score (средняя), %", f"{f1_rf:.3f}", f"{f1_logreg:.3f}"],
    ]
    table1_headers = ["Метрика", "RandomForestClassifier", "LogisticRegression"]

    # Таблица 2
    table2_data = []
    for label in class_names:
        # Для RandomForest
        if label in report_rf:
            rf_prec = f"{report_rf[label]['precision']*100:.3f}"
            rf_rec = f"{report_rf[label]['recall']*100:.3f}"
            rf_f1 = f"{report_rf[label]['f1-score']*100:.3f}"
            rf_sup = int(report_rf[label]['support'])
        else:
            rf_prec = rf_rec = rf_f1 = "-"
            rf_sup = "-"
        table2_data.append([
            label, "RandomForest",
            rf_prec, rf_rec, rf_f1, rf_sup
        ])
        # Для LogisticRegression
        if label in report_logreg:
            logreg_prec = f"{report_logreg[label]['precision']*100:.3f}"
            logreg_rec = f"{report_logreg[label]['recall']*100:.3f}"
            logreg_f1 = f"{report_logreg[label]['f1-score']*100:.3f}"
            logreg_sup = int(report_logreg[label]['support'])
        else:
            logreg_prec = logreg_rec = logreg_f1 = "-"
            logreg_sup = "-"
        table2_data.append([
            "", "LogisticRegression",
            logreg_prec, logreg_rec, logreg_f1, logreg_sup
        ])
    table2_headers = ["Вещество", "Метод", "Precision, %", "Recall, %", "F1-score, %", "Поддержка"]

    # Вывод в консоль
    print("\n=== Сравнение моделей ===\n")
    print(tabulate(table1_data, headers=table1_headers, tablefmt="grid"))
    print("\n=== Результаты по классам веществ ===\n")
    print(tabulate(table2_data, headers=table2_headers, tablefmt="grid"))

    # Сохранение через tabulate
    with open("model_comparison_table1.md", "w", encoding="utf-8") as f:
        f.write(tabulate(table1_data, headers=table1_headers, tablefmt="pipe"))
    
    with open("model_comparison_table2.md", "w", encoding="utf-8") as f:
        f.write(tabulate(table2_data, headers=table2_headers, tablefmt="pipe"))
    
    print("\n✓ Таблицы сохранены в model_comparison_table1.md и model_comparison_table2.md")


def generate_prediction_comparison_table(
    y_true, y_pred_rf, y_pred_logreg,
    probas_rf, probas_logreg, rf_classes, logreg_classes, class_names
):
    table = []
    headers = ["№", "Истинная метка", "Модель", "Предсказанная метка", "Вероятности", "Корректно?", "Уверенность, %"]
    
    for i in range(len(y_true)):
        # RandomForest
        rf_probs_str = format_probabilities(probas_rf[i], rf_classes, class_names)
        rf_correct = "✓" if y_pred_rf[i] == y_true[i] else "✗"
        rf_conf = f"{np.max(probas_rf[i])*100:.1f}%"
        
        # LogisticRegression  
        logreg_probs_str = format_probabilities(probas_logreg[i], logreg_classes, class_names)
        logreg_correct = "✓" if y_pred_logreg[i] == y_true[i] else "✗"
        logreg_conf = f"{np.max(probas_logreg[i])*100:.1f}%"
        
        table.append([i+1, y_true[i], "RF", y_pred_rf[i], rf_probs_str, rf_correct, rf_conf])
        table.append([i+1, y_true[i], "LogReg", y_pred_logreg[i], logreg_probs_str, logreg_correct, logreg_conf])
    
    print("\n=== Сравнительная таблица предсказаний моделей ===\n")
    print(tabulate(table, headers=headers, tablefmt="grid"))



def generate_synthetic_data():
    np.random.seed(42)
    substances = ['A', 'B', 'C']
    wave_numbers = np.linspace(100, 1000, num=10)
    data = []
    for substance in substances:
        for wave_number in wave_numbers:
            for _ in range(3):
                amplitude = np.random.uniform(0.5, 1.9)
                data.append({'substance': substance, 'wave_number': wave_number, 'amplitude': amplitude})
    df = pd.DataFrame(data)
    return df, wave_numbers

def load_csv_data(filepath):
    """
    Загружает экспериментальные спектральные данные из CSV-файла в длинном формате.
    Ожидается наличие колонок: 'substance', 'step', 'av_analyt_amp'.
    """
    df = pd.read_csv(filepath, sep=';')
    
    # Отбираем и переименовываем нужные колонки
    df = df[['substance', 'step', 'av_analyt_amp']].copy()
    df.rename(columns={'step': 'wave_number', 'av_analyt_amp': 'amplitude'}, inplace=True)
    
    # Получаем упорядоченный список уникальных волновых чисел
    wave_numbers = sorted(df['wave_number'].unique())
    
    return df, wave_numbers


# --- Выбор источника данных ---
if '--synthetic' in sys.argv:
    print("Используются синтетические данные.")
    df, wave_numbers = generate_synthetic_data()
elif '--csv' in sys.argv:
    idx = sys.argv.index('--csv')
    if idx+1 >= len(sys.argv):
        print("Ошибка: после --csv должен идти путь к файлу.")
        sys.exit(1)
    csv_path = sys.argv[idx+1]
    print(f"Загрузка данных из файла: {csv_path}")
    df, wave_numbers = load_csv_data(csv_path)
else:
    print("Укажите источник данных: --synthetic или --csv путь_к_файлу")
    sys.exit(1)

# Группируем и считаем среднее и дисперсию
grouped = (
    df.groupby(['substance', 'wave_number'])['amplitude']
    .agg(amplitude_variance='var', amplitude_mean='mean')  # Считаем дисперсию и среднее
    .reset_index()
)

# Объединяем исходный DataFrame с результатами группировки
var_df = pd.merge(df, grouped, on=['substance', 'wave_number'], how='left')

# Сортируем по substance и wave_number
var_df = var_df.sort_values(by=["substance", "wave_number"]).reset_index(drop=True)

# Вывод
print("Таблица с исходными данными, средними и дисперсиями по группам:")
print(var_df)

# Визуализация спектров веществ
plt.figure(figsize=(8, 5))

for substance in df['substance'].unique():
    subset = df[df['substance'] == substance]
    plt.plot(subset['wave_number'], subset['amplitude'], marker='o', label=substance)

plt.xlabel('Длина волны (wave number)')
plt.ylabel('Амплитуда')
plt.title('Спектры условных веществ')
plt.legend()
plt.grid(True)
plt.show()

# Предполагаем, что df - это DataFrame с колонками: substance, wave_number, amplitude

# Усредняем данные по substance и wave_number
df_mean = df.groupby(['substance', 'wave_number'], as_index=False)['amplitude'].mean()

# Преобразуем в широкий формат
df_wide = df_mean.pivot(index='substance', columns='wave_number', values='amplitude').reset_index()

# Переименуем колонки для удобства
df_wide.columns = ['substance'] + [f'amp_{int(col)}' for col in df_wide.columns[1:]]

print("Таблица с признаками:")
print(df_wide)

# Подготовка X и y
X = df_wide.drop('substance', axis=1)
y = df_wide['substance']

# --- Новый блок: различие для --synthetic и --csv ---
if '--synthetic' in sys.argv:
    # Так как у нас по одному примеру на вещество, добавим немного шума и создадим больше данных для обучения
    # Сделаем по 50 примеров на каждое вещество, добавляя случайный шум к амплитудам
    def augment_data(row, n_samples=50, noise_level=0.2):
        samples = []
        for _ in range(n_samples):
            noisy_features = row[1:] + np.random.normal(0, noise_level, size=len(row[1:]))
            samples.append(noisy_features)
        return np.array(samples)

    X_augmented = []
    y_augmented = []

    for _, row in df_wide.iterrows():
        samples = augment_data(row)
        X_augmented.append(samples)
        y_augmented.extend([row['substance']] * samples.shape[0])

    X_augmented = np.vstack(X_augmented)
    y_augmented = np.array(y_augmented)
else:
    # Для --csv: используем данные как есть, без шума и увеличения
    X_augmented = X.values
    y_augmented = y.values

# Разбиваем на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X_augmented, y_augmented, test_size=0.2, random_state=42)

# Размеры выборок
print(f"Размер обучающей выборки: {X_train.shape}, метки: {y_train.shape}")
print(f"Размер тестовой выборки: {X_test.shape}, метки: {y_test.shape}")

# Уникальные вещества
unique_labels = np.unique(y_train)
n_classes = len(unique_labels)

print(unique_labels)

# Сколько признаков (длин волн)
n_features = X_train.shape[1]

# Для каждой длины волны собираем амплитуды по веществам
data_per_label = {label: [] for label in unique_labels}

for label in unique_labels:
    spectra = X_train[y_train == label]  # Все спектры данного вещества
    # Разделить по признакам (по длинам волн)
    for feature_idx in range(n_features):
        if len(data_per_label[label]) < n_features:
            data_per_label[label].append([])
        data_per_label[label][feature_idx].extend(spectra[:, feature_idx])

# Настроим смещения для группировки boxplot'ов
width = 0.2  # ширина одного boxplot
positions = []
for i in range(n_features):
    center = i  # центральная точка длины волны
    group_positions = center + width * (np.arange(n_classes) - (n_classes-1)/2)
    positions.append(group_positions)
positions = np.array(positions).T  # транспонируем

# Цвета для веществ
colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

# Рисуем
fig, ax = plt.subplots(figsize=(18, 8))

for idx, label in enumerate(unique_labels):
    bp = ax.boxplot(
        data_per_label[label],
        positions=positions[idx],
        widths=width * 0.8,
        patch_artist=True,
        boxprops=dict(facecolor=colors[idx]),
        medianprops=dict(color='black'),
        showfliers=False  # выбросы не нужны, мы сами отрисуем точки
    )
    # Теперь накладываем точки
    for feat_idx in range(n_features):
        x_pos = positions[idx][feat_idx]  # позиция boxplot'а
        y_vals = data_per_label[label][feat_idx]  # амплитуды для этого признака
        # Добавляем лёгкий разброс по оси X для красоты
        jitter = np.random.normal(loc=0, scale=width*0.2, size=len(y_vals))
        ax.scatter(
            x_pos + jitter,  # с небольшим разбросом
            y_vals,
            color=colors[idx],
            alpha=0.6,
            s=10  # размер точек
        )

# Оформление
ax.set_xticks(range(n_features))
ax.set_xticklabels([f"{i+1}" for i in range(n_features)], rotation=45)
ax.set_xlabel("Длина волны (номер признака)")
ax.set_ylabel("Амплитуда")
ax.set_title("Разброс амплитуд по длинам волн для каждого вещества")
ax.grid(axis='y')

# Легенда
legend_elements = [Patch(facecolor=colors[i], label=f"Вещество {unique_labels[i]}") for i in range(n_classes)]

ax.legend(
    handles=legend_elements,
    title="Вещества",
    loc='upper center',
    bbox_to_anchor=(0.5, -0.15),
    ncol=len(unique_labels)
)

plt.tight_layout()
plt.show()

# Обучаем классификатор (случайный лес)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Предсказания
y_pred = clf.predict(X_test)

# Оценка качества
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification report:\n", classification_report(y_test, y_pred))

# Получаем отчеты в виде dict
report_rf = classification_report(y_test, y_pred, output_dict=True)

# Предполагается, что clf - обученный RandomForestClassifier
features = X_train.shape[1]
feature_names = [f'amp_{wn}' for wn in wave_numbers]

importances = clf.feature_importances_

plt.bar(feature_names, importances)
plt.xlabel('Признаки (длины волн)')
plt.ylabel('Важность признака')
plt.title('Важность признаков для модели классификации')
plt.show()

# Получаем вероятности для первых 5 спектров из тестовой выборки
probas = clf.predict_proba(X_test[:5])
predicted = clf.predict(X_test[:5])
true_labels = y_test[:5]

# Получаем имена классов в том порядке, в котором идут вероятности
class_names = clf.classes_

print("Train:", Counter(y_train))
print("Test:", Counter(y_test))

print("Вероятностные предсказания для 5 спектров из тестовой выборки:\n")
print_model_probabilities("RandomForest", probas, predicted, true_labels, clf.classes_, class_names)
# Обучаем логистическую регрессию
logreg = LogisticRegression(max_iter=1000, random_state=42)
logreg.fit(X_train, y_train)

# Предсказания логистической регрессии
y_pred_logreg = logreg.predict(X_test)

# Оценка качества
print("\n[Логистическая регрессия]")
print("Accuracy:", accuracy_score(y_test, y_pred_logreg))
print("Classification report:\n", classification_report(y_test, y_pred_logreg))

report_logreg = classification_report(y_test, y_pred_logreg, output_dict=True)

# Получаем вероятности для первых 5 спектров из тестовой выборки (логистическая регрессия)
logreg_probas = logreg.predict_proba(X_test[:5])
logreg_predicted = logreg.predict(X_test[:5])

print("Вероятностные предсказания (логистическая регрессия) для 5 спектров из тестовой выборки:\n")
print_model_probabilities("LogisticRegression", logreg_probas, logreg_predicted, true_labels, logreg.classes_, class_names)


# Генерация и сохранение таблиц сравнения моделей
generate_model_comparison_tables(
    y_test, y_pred, y_pred_logreg,
    class_names,
    report_rf, report_logreg
)

# После получения вероятностей и предсказаний обеих моделей:
# (используем первые 5 объектов тестовой выборки, как в вашем примере)
generate_prediction_comparison_table(
    true_labels, predicted, logreg_predicted,
    probas, logreg_probas, clf.classes_, logreg.classes_, class_names
)
