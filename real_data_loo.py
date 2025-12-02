import pandas as pd
import numpy as np
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, classification_report
from tabulate import tabulate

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

def format_probabilities(probas_row, model_classes, all_class_names):
    """Безопасная функция форматирования"""
    probs_dict = {}
    for j in range(min(len(probas_row), len(model_classes))):
        probs_dict[model_classes[j]] = float(probas_row[j])
    
    result = []
    for class_name in all_class_names:
        result.append(f"{class_name}: {probs_dict.get(class_name, 0)*100:.1f}%")
    return ", ".join(result)

def analyze_real_data(filepath):
    """Полный анализ реальных данных с LOO"""
    print("=== АНАЛИЗ РЕАЛЬНЫХ СПЕКТРОВ С LOO ===")
    
    # 1. Загрузка данных
    df, wave_numbers = load_csv_data(filepath)
    print(f"Загружено {len(df)} спектров, {len(wave_numbers)} длин волн")
    
    # 2. Подготовка X, y - ВСЕ спектры отдельно!
    def prepare_all_spectra(df, wave_numbers):
        """Каждый спектр = отдельная строка с уникальным ID"""
        # 1. Создаем уникальный ID для каждого набора измерений
        df['spectrum_id'] = df.groupby('substance').cumcount() + 1

        X_list, y_list = [], []

        # 2. Для каждого вещества и каждого спектра
        for substance, group in df.groupby(['substance', 'spectrum_id']):
            # Берем ВСЕ измерения этого спектра
            spectrum_data = group.set_index('wave_number')['amplitude']

            # Создаем полный вектор (пропуски = 0)
            full_spectrum = np.zeros(len(wave_numbers))
            for i, wn in enumerate(wave_numbers):
                if wn in spectrum_data.index:
                    full_spectrum[i] = spectrum_data[wn]

            X_list.append(full_spectrum)
            y_list.append(substance)
        return np.array(X_list), np.array(y_list)
            
    X, y = prepare_all_spectra(df, wave_numbers)
    class_names = np.unique(y)
    # Создаем df_wide для вывода - все строки и все признаки
    df_wide_for_print = pd.DataFrame(X, columns=[f'wn_{int(wn)}' for wn in wave_numbers])
    df_wide_for_print['substance'] = y
    print(df_wide_for_print)

    print(f"\nX.shape: {X.shape} (образцов × длин волн)")
    print(f"Классы: {class_names}")
    print(f"Образцов по классам:")
    for cls in class_names:
        count = np.sum(y == cls)
        print(f"  {cls}: {count}")
    
    # 3. LOO кросс-валидация
    loo = LeaveOneOut()
    all_y_true = []
    all_y_pred_rf = []
    all_y_pred_logreg = []
    
    for train_idx, test_idx in loo.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        
        # RandomForest
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_tr, y_tr)
        all_y_pred_rf.extend(rf.predict(X_te))
        
        # LogisticRegression
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(X_tr, y_tr)
        all_y_pred_logreg.extend(lr.predict(X_te))
        
        all_y_true.extend(y_te)
    
    y_test = np.array(all_y_true)
    y_pred_rf = np.array(all_y_pred_rf)
    y_pred_logreg = np.array(all_y_pred_logreg)
    
    # Метрики
    print(f"\nRF Accuracy: {accuracy_score(y_test, y_pred_rf):.3f}")
    print(f"LR Accuracy: {accuracy_score(y_test, y_pred_logreg):.3f}")
    
    # 4. Финальное обучение для вероятностей
    clf_final = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_final.fit(X, y)
    logreg_final = LogisticRegression(max_iter=1000, random_state=42)
    logreg_final.fit(X, y)
    
    # 5. Таблица первых 5 примеров
    n_show = min(5, len(X))
    probas_rf = clf_final.predict_proba(X[:n_show])
    probas_logreg = logreg_final.predict_proba(X[:n_show])
    preds_rf = clf_final.predict(X[:n_show])
    preds_logreg = logreg_final.predict(X[:n_show])
    true_labels = y[:n_show]
    
    table = []
    headers = ["№", "Истинная", "Модель", "Предсказание", "Вероятности", "✓/✗", "Уверенность%"]
    
    for i in range(n_show):
        # RF
        rf_probs_str = format_probabilities(probas_rf[i], clf_final.classes_, class_names)
        rf_correct = "✓" if preds_rf[i] == true_labels[i] else "✗"
        rf_conf = f"{np.max(probas_rf[i])*100:.1f}"
        table.append([i+1, true_labels[i], "RF", preds_rf[i], rf_probs_str, rf_correct, rf_conf])
        
        # LogReg
        lr_probs_str = format_probabilities(probas_logreg[i], logreg_final.classes_, class_names)
        lr_correct = "✓" if preds_logreg[i] == true_labels[i] else "✗"
        lr_conf = f"{np.max(probas_logreg[i])*100:.1f}"
        table.append([i+1, true_labels[i], "LogReg", preds_logreg[i], lr_probs_str, lr_correct, lr_conf])
    
    print("\n=== Сравнительная таблица предсказаний моделей ===\n")
    print(tabulate(table, headers=headers, tablefmt="grid"))
    
    print(f"\n✓ LOO завершено: {len(y_test)} образцов проанализировано")
    return y_test, y_pred_rf, y_pred_logreg

# === ЗАПУСК ===
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Использование: python real_data_loo.py путь_к_csv")
        sys.exit(1)
    
    filepath = sys.argv[1]
    y_test, y_pred_rf, y_pred_logreg = analyze_real_data(filepath)
