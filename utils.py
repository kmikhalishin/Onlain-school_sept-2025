# Функции для аналитической работы:

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels import robust
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
import plotly.express as px
import pickle 
from IPython.display import display_html
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from math import ceil


# Создаём таблицу(DataFrame) с информацией по каждому столбцу, используя две функции
def preview_unique_values(series: pd.Series, max_samples: int = 8, threshold: int = 15) -> str:
    """Короткий превью уникальных значений по столбцу (с ограничением длины)."""
    unique_vals = series.dropna().unique()
    n = len(unique_vals)
    if n == 0:
        return ""
    if n < threshold:
        samples, suffix = unique_vals, ""
    else:
        samples, suffix = unique_vals[:max_samples], ", ..."
    return ", ".join(str(x).replace("\n", " ") for x in samples) + suffix

def summarize_df(df: pd.DataFrame, dataset_name: str = "Dataset") -> pd.DataFrame:
    """
    Сводка по одному датафрейму:
    - типы данных
    - количество непустых / пустых значений
    - доля пропусков
    - количество уникальных
    - примеры уникальных значений
    """
    summary = pd.DataFrame({
        "dtype": df.dtypes,
        "not_null": df.notnull().sum(),
        "null_count": df.isnull().sum(),
        "missing (%)": (df.isnull().mean() * 100).round(2),
        "n_unique": df.nunique(dropna=True),
        "unique_samples": df.apply(preview_unique_values)
    })
    summary.index.name = "column"
    summary = summary.reset_index()
    summary.insert(0, "dataset", dataset_name)
    return summary

def show_shape(df, df_name: str = "DataFrame"):
    """
    Универсальная функция для отображения количества строк и столбцов датафрейма.
    
    Параметры:
    ----------
    df : Датафрейм, который нужно проанализировать.
    df_name : Название датафрейма (по умолчанию 'DataFrame').
    """
    rows, cols = df.shape
    print(f" DataFrame: {df_name}")
    print(f" ➜ Количество строк: {rows}")
    print(f" ➜ Количество столбцов: {cols}")


def show_duplicate(df):
    """
    Универсальная функция для поиска дубликатов в DataFrame.
    
    Параметры:
    df : pd.DataFrame — датафрейм, который нужно показать
    """
    print(f" ➜ Количество полных дубликатов строк: {df.duplicated(keep='first').sum()}")

def show_describe(df):
    """
    Универсальная функция для просмотра describe DataFrame.
    
    Параметры:
    df : pd.DataFrame — датафрейм, который нужно показать
    """
    print(df.describe())

def show_unique(df, column, n=10):
    """
    Функция для вывода уникальных значений в выбранном столбце датафрейма.

    Параметры:
    df : pd.DataFrame — датафрейм, в котором ищем уникальные значения
    column : str — название столбца
    n : int — количество уникальных значений для вывода (по умолчанию 10)
    """
    if column not in df.columns:
        print(f"⚠️ Столбец '{column}' не найден в датафрейме!")
        return
    
    unique_vals = df[column].unique()
    print(f"\n Уникальные значения в столбце '{column}':")
    print(unique_vals[:n])
    print(f"\nВсего уникальных значений: {len(unique_vals)}")

def save_df(df, filename, file_format='xlsx'):
    """
    Универсальная функция для сохранения датафрейма в файл.

    Параметры:
    df : pd.DataFrame — датафрейм, который нужно сохранить
    filename : str — имя файла без расширения
    file_format : str — формат файла ('csv' или 'excel'), по умолчанию 'xlsx'
    """
    try:
        if file_format.lower() == 'csv':
            df.to_csv(f"{filename}.csv", index=False)
            print(f"✅ Датафрейм успешно сохранён как {filename}.csv")
        
        elif file_format.lower() in ['xlsx', 'excel']:
            df.to_excel(f"{filename}.xlsx", index=False)
            print(f"✅ Датафрейм успешно сохранён как {filename}.xlsx")
        
        else:
            print("⚠️ Укажите правильный формат файла: 'csv' или 'excel'")
    
    except Exception as e:
        print(f"❌ Ошибка при сохранении файла: {e}")

def show_numeric_stats(df, cols=None, float_format="{:,.2f}"):
    """
    Расширенная статистика по числовым столбцам:
    describe + median + mode + range, с выводом через display().

    cols: список столбцов; если None — берём все числовые.
    float_format: формат отображения чисел (по умолчанию 2 знака).
    """
    # выбираем столбцы
    cols = cols or df.select_dtypes(include=["number"]).columns
    if len(cols) == 0:
        print("Нет числовых столбцов для показа.")
        return

    # собираем таблицу
    stats = df[cols].describe().T
    stats["median"] = df[cols].median()
    stats["mode"]   = df[cols].mode().iloc[0]
    stats["range"]  = df[cols].max() - df[cols].min()
    stats["cv"]     = (stats["std"] / stats["mean"]).round(2)
    stats["IQR"]    = df[cols].quantile(0.75) - df[cols].quantile(0.25)

    # форматируем вывод (только для отображения)
    old_fmt = pd.options.display.float_format
    pd.options.display.float_format = float_format.format
    try:
        display(stats)
    finally:
        pd.options.display.float_format = old_fmt


# def plot_numeric_distributions(df, cols=None, bins=30, log_x=False, figsize=(14, 4)):
#     """
#     Рисует для каждого числового столбца: гистограмму и boxplot.
#     - df: DataFrame
#     - cols: список столбцов; если None — берём все числовые из df
#     - bins: число бинов для гистограммы
#     - log_x: логарифмическая шкала по X для гистограммы (полезно при сильных хвостах)
#     - figsize: размер фигуры на один столбец
#     """
#     # берём только числовые столбцы
#     numeric_cols = cols or df.select_dtypes(include=["number"]).columns

#     for col in numeric_cols:
#         s = pd.to_numeric(df[col], errors="coerce")
#         s = s.replace([np.inf, -np.inf], np.nan).dropna()
#         if s.empty:
#             continue

#         fig, axes = plt.subplots(1, 2, figsize=figsize)

#         # гистограмма
#         axes[0].hist(s, bins=bins)
#         if log_x:
#             axes[0].set_xscale("log")
#         axes[0].set_title(f"Гистограмма — {col}")
#         axes[0].set_ylabel("Count")

#         # boxplot
#         sns.boxplot(x=s, ax=axes[1])
#         axes[1].set_title(f"Boxplot — {col}")
#         axes[1].set_xlabel(col)

#         plt.tight_layout()
#         plt.show()

def plot_categorical_distributions(df, cols=None, max_unique=30, n_cols=2, color="skyblue"):
    """
    Визуализация распределения категориальных признаков через countplot.

    Параметры:
    ----------
    df : pd.DataFrame
        Датафрейм с данными.
    cols : list | None
        Список категориальных столбцов. Если None — выбираем автоматически.
    max_unique : int
        Максимальное число уникальных значений для отображения (по умолчанию 30).
    n_cols : int
        Количество колонок в сетке графиков.
    color : str
        Цвет столбцов на графиках.
    """

    # если список не передан — выбираем категориальные сами
    cat_cols = cols or df.select_dtypes(include=["object", "category"]).columns.tolist()
    cat_cols = [col for col in cat_cols if df[col].nunique() <= max_unique]

    if not cat_cols:
        print("❌ Нет категориальных признаков для отображения.")
        return

    # параметры сетки
    n_rows = (len(cat_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 5 * n_rows))
    axes = axes.flatten()

    # строим графики
    for i, col in enumerate(cat_cols):
        sns.countplot(data=df, x=col, ax=axes[i], color=color, order=df[col].value_counts().index)
        axes[i].set_title(f"{col} (Top {df[col].nunique()})", fontsize=14)
        axes[i].tick_params(axis="x", rotation=90)

        # показываем значения поверх столбцов
        for p in axes[i].patches:
            axes[i].annotate(f"{int(p.get_height())}", 
                             (p.get_x() + p.get_width() / 2., p.get_height()),
                             ha="center", va="bottom", fontsize=9)

    # удаляем пустые оси, если колонок меньше, чем подграфиков
    for j in range(len(cat_cols), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()

# def detect_outliers_iqr(df, plot=False):
#     """
#     Поиск выбросов методом IQR для всех числовых столбцов датафрейма.
#     Выводит информацию по каждой колонке.
#     """
#     num_cols = df.select_dtypes(include=[np.number]).columns

#     for col in num_cols:
#         s = pd.to_numeric(df[col], errors="coerce").dropna()
#         if s.empty:
#             continue

#         # Квантили и IQR
#         q1, q3 = s.quantile(0.25), s.quantile(0.75)
#         iqr = q3 - q1
#         low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr

#         # Находим выбросы
#         outliers = s[(s < low) | (s > high)]

#         # Вывод результата
#         print(f"\nКолонка: {col}")
#         print(f"Количество выбросов: {len(outliers)}")
#         if not outliers.empty:
#             print(f"Мин. выброс: {outliers.min()}, Макс. выброс: {outliers.max()}")
#             print(f"Примеры индексов выбросов: {outliers.index.tolist()[:10]}")
#         else:
#             print("Выбросов не найдено")

# def detect_outliers_zscore(df, threshold=3.0):
#     """
#     Поиск выбросов методом Z-score для всех числовых столбцов датафрейма.
#     """
#     num_cols = df.select_dtypes(include=[np.number]).columns

#     for col in num_cols:
#         s = pd.to_numeric(df[col], errors="coerce").dropna()
#         if s.empty:
#             continue

#         z_scores = np.abs(stats.zscore(s))
#         outliers = s[z_scores > threshold]

#         print(f"\nКолонка: {col}")
#         print(f"Количество выбросов: {len(outliers)}")
#         if not outliers.empty:
#             print(f"Мин. выброс: {outliers.min()}, Макс. выброс: {outliers.max()}")
#             print(f"Примеры индексов выбросов: {outliers.index.tolist()[:10]}")
#         else:
#             print("Выбросов не найдено")


# def detect_outliers_modified_z(df, threshold=3.5):
#     """
#     Поиск выбросов методом Modified Z-score (на основе медианы и MAD).
#     """
#     num_cols = df.select_dtypes(include=[np.number]).columns

#     for col in num_cols:
#         s = pd.to_numeric(df[col], errors="coerce").dropna()
#         if s.empty:
#             continue

#         median = s.median()
#         mad = robust.mad(s)
#         if mad == 0:
#             continue

#         mod_z = 0.6745 * (s - median) / mad
#         outliers = s[np.abs(mod_z) > threshold]

#         print(f"\nКолонка: {col}")
#         print(f"Количество выбросов: {len(outliers)}")
#         if not outliers.empty:
#             print(f"Мин. выброс: {outliers.min()}, Макс. выброс: {outliers.max()}")
#             print(f"Примеры индексов выбросов: {outliers.index.tolist()[:10]}")
#         else:
#             print("Выбросов не найдено")


# def detect_outliers_iforest(df, contamination=0.05, random_state=42):
#     """
#     Поиск выбросов методом Isolation Forest.
#     """
#     num_cols = df.select_dtypes(include=[np.number]).columns

#     for col in num_cols:
#         s = pd.to_numeric(df[col], errors="coerce").dropna()
#         if s.empty:
#             continue

#         model = IsolationForest(contamination=contamination, random_state=random_state)
#         preds = model.fit_predict(s.values.reshape(-1, 1))
#         outliers = s[preds == -1]

#         print(f"\nКолонка: {col}")
#         print(f"Количество выбросов: {len(outliers)}")
#         if not outliers.empty:
#             print(f"Мин. выброс: {outliers.min()}, Макс. выброс: {outliers.max()}")
#             print(f"Примеры индексов выбросов: {outliers.index.tolist()[:10]}")
#         else:
#             print("Выбросов не найдено")


# def detect_outliers_lof(df, n_neighbors=20, contamination=0.05):
#     """
#     Поиск выбросов методом Local Outlier Factor (LOF).
#     """
#     num_cols = df.select_dtypes(include=[np.number]).columns

#     for col in num_cols:
#         s = pd.to_numeric(df[col], errors="coerce").dropna()
#         if s.empty:
#             continue

#         model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
#         preds = model.fit_predict(s.values.reshape(-1, 1))
#         outliers = s[preds == -1]

#         print(f"\nКолонка: {col}")
#         print(f"Количество выбросов: {len(outliers)}")
#         if not outliers.empty:
#             print(f"Мин. выброс: {outliers.min()}, Макс. выброс: {outliers.max()}")
#             print(f"Примеры индексов выбросов: {outliers.index.tolist()[:10]}")
#         else:
#             print("Выбросов не найдено")


# ---- БАЗОВАЯ СВОДКА ДЛЯ ОДНОЙ СЕРИИ ----
def _summarize_numeric_series(s):
    """
    Сводка по одной числовой серии:
    - n, Q1, Q2 (медиана), Q3, Q4 (макс.)
    - mean, mode
    - n/% равных median/mean/mode
    - IQR, верхняя граница по Тьюки
    - выбросы по IQR (n/%)
    - CV = std/mean
    """
    s = pd.to_numeric(s, errors="coerce").dropna()
    n = int(len(s))
    if n == 0:
        return {
            "Всего наблюдений": 0,
            "Q1": np.nan, "Q2 (медиана)": np.nan, "Q3": np.nan, "Q4 (макс.)": np.nan,
            "Среднее": np.nan, "Мода": np.nan,
            "IQR": np.nan, "IQR high": np.nan,
            "К-во = медиане": 0, "% = медиане": np.nan,
            "К-во = среднему": 0, "% = среднему": np.nan,
            "К-во = моде": 0, "% = моде": np.nan,
            "Выбросов (IQR)": 0, "% выбросов": np.nan,
            "CV": np.nan
        }

    q1 = s.quantile(0.25)
    q2 = s.median()
    q3 = s.quantile(0.75)
    q4 = s.max()

    mean_val = s.mean()
    std_val  = s.std(ddof=1)
    mode_series = s.mode()
    mode_val = mode_series.iloc[0] if not mode_series.empty else np.nan

    # IQR
    iqr = q3 - q1
    high = q3 + 1.5 * iqr
    low  = q1 - 1.5 * iqr

    # выбросы
    outliers_mask = (s < low) | (s > high)
    n_out = int(outliers_mask.sum())
    pct_out = n_out / n * 100

    # совпадения
    n_eq_median = int((s == q2).sum())
    n_eq_mean   = int((s == mean_val).sum())
    n_eq_mode   = int((s == mode_val).sum()) if pd.notna(mode_val) else 0

    # проценты совпадений
    pct_eq_median = n_eq_median / n * 100
    pct_eq_mean   = n_eq_mean / n * 100
    pct_eq_mode   = n_eq_mode / n * 100 if n > 0 else 0

    # CV
    cv_val = std_val / mean_val if mean_val != 0 else np.nan

    return {
        "Всего наблюдений": n,
        "Q1": round(q1, 2),
        "Q2 (медиана)": round(q2, 2),
        "Q3": round(q3, 2),
        "Q4 (макс.)": round(q4, 2),
        "Среднее": round(mean_val, 2),
        "Мода": round(mode_val, 2) if pd.notna(mode_val) else np.nan,
        "IQR": round(iqr, 2), "IQR high": round(high, 2),
        "К-во = медиане": n_eq_median, "% = медиане": round(pct_eq_median, 2),
        "К-во = среднему": n_eq_mean, "% = среднему": round(pct_eq_mean, 2),
        "К-во = моде": n_eq_mode, "% = моде": round(pct_eq_mode, 2),
        "Выбросов (IQR)": n_out, "% выбросов": round(pct_out, 2),
        "CV": round(cv_val, 2) if pd.notna(cv_val) else np.nan
    }

# ---- СВОДКА ДЛЯ ВСЕХ ЧИСЛОВЫХ КОЛОНОК (БЕЗ ГРУПП) ----
def summarize_numeric_columns(
    df,
    cols=None,             # список столбцов; если None — возьмем все числовые
    round_decimals=2,      # сколько знаков округлять
    percent_as_str=True,   # проценты строкой ('12.3%') или числом
    sort_by="Всего наблюдений",
    ascending=False
):
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()

    rows = []
    for col in cols:
        stats = _summarize_numeric_series(df[col])
        row = {"Метрика": col}
        row.update(stats)
        rows.append(row)

    res = pd.DataFrame(rows)

    # округление числовых метрик
    for c in ["Медиана", "Среднее", "Мода", "Q1", "Q3", "IQR", "IQR high", "CV"]:
        if c in res.columns:
            res[c] = res[c].astype(float).round(round_decimals)

    # проценты: строкой или числом
    pct_cols = ["% = медиане", "% = среднему", "% = моде", "% выбросов"]
    if percent_as_str:
        for c in pct_cols:
            if c in res.columns:
                res[c] = res[c].astype(float).round(1).astype(str) + "%"
    else:
        for c in pct_cols:
            if c in res.columns:
                res[c] = res[c].astype(float).round(1)

    if sort_by and sort_by in res.columns:
        res = res.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return res

# ---- СВОДКА ОДНОЙ МЕТРИКИ ПО ГРУППЕ ----
def summarize_numeric_by_group(
    df,
    value_col,             # числовая метрика, например "Impressions"
    group_col,             # "Source" или список ["Source","Campaign"]
    round_decimals=2,
    percent_as_str=True,
    sort_by="Всего наблюдений",
    ascending=False
):
    group_cols = group_col if isinstance(group_col, (list, tuple)) else [group_col]

    results = []
    for keys, part in df.groupby(group_cols, dropna=False):
        group_key = " | ".join(f"{c}={v}" for c, v in zip(group_cols, keys)) if isinstance(keys, tuple) else f"{group_cols[0]}={keys}"
        s = pd.to_numeric(part[value_col], errors="coerce").dropna()
        stats = _summarize_numeric_series(s)
        row = {"Группа": group_key, "Метрика": value_col}
        row.update(stats)
        results.append(row)

    res = pd.DataFrame(results)

    # округление числовых метрик
    for c in ["Медиана", "Среднее", "Мода", "Q1", "Q3", "IQR", "IQR high", "CV"]:
        if c in res.columns:
            res[c] = res[c].astype(float).round(round_decimals)

    # проценты формат
    pct_cols = ["% = медиане", "% = среднему", "% = моде", "% выбросов"]
    if percent_as_str:
        for c in pct_cols:
            if c in res.columns:
                res[c] = res[c].astype(float).round(1).astype(str) + "%"
    else:
        for c in pct_cols:
            if c in res.columns:
                res[c] = res[c].astype(float).round(1)

    if sort_by and sort_by in res.columns:
        res = res.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return res

# ---- СВОДКА ВСЕХ ЧИСЛОВЫХ ПО ГРУППЕ ----
def summarize_all_numeric_by_group(
    df,
    group_col,
    cols=None,
    round_decimals=2,
    percent_as_str=True,
    sort_by=("Метрика", "Всего наблюдений"),
    ascending=(True, False)
):
    if cols is None:
        cols = df.select_dtypes(include=["number"]).columns.tolist()

    frames = []
    for value_col in cols:
        part = summarize_numeric_by_group(
            df=df,
            value_col=value_col,
            group_col=group_col,
            round_decimals=round_decimals,
            percent_as_str=percent_as_str,
            sort_by=None,
            ascending=False
        )
        frames.append(part)

    res = pd.concat(frames, ignore_index=True)

    if sort_by is not None:
        if isinstance(sort_by, (list, tuple)):
            res = res.sort_values(list(sort_by), ascending=ascending).reset_index(drop=True)
        else:
            res = res.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return res

# ---------- 0) Служебное ----------
def cat_columns(df, include_low_card_numeric=False, max_unique_for_numeric=20, exclude=None):
    """
    Возвращает список категориальных столбцов для КОНКРЕТНОГО df.
    По умолчанию: object/category. Опционально добавляем числовые с низкой кардинальностью.
    """
    exclude = set(exclude or [])
    cats = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if include_low_card_numeric:
        for c in df.select_dtypes(include=[np.number]).columns:
            if c in exclude:
                continue
            nun = df[c].nunique(dropna=True)
            if 1 < nun <= max_unique_for_numeric:
                cats.append(c)
    return [c for c in cats if c not in exclude]


# ---------- 1) Сводка категориальных (внутри df) ----------
def summarize_categoricals(
    df,
    cols=None,
    include_low_card_numeric=False,
    max_unique_for_numeric=20,
    rare_threshold=0.01,
    keep_order=True,
    show=True,           # <- показывать таблицу и печатать заголовок?
    title="📊 Сводка категориальных признаков:",
    return_df=False      # <- возвращать DataFrame?
):
    """
    Готовит сводку категориальных колонок:
    column | dtype | n_unique | missing | top | top_count | top_share (%) | rare_cats (<X%) | rare_rows_share (%)
    """
    # выбор колонок
    def _cat_columns(df, include_low_card_numeric=False, max_unique_for_numeric=20, exclude=None):
        exclude = set(exclude or [])
        cats = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if include_low_card_numeric:
            for c in df.select_dtypes(include=[np.number]).columns:
                if c in exclude:
                    continue
                nun = df[c].nunique(dropna=True)
                if 1 < nun <= max_unique_for_numeric:
                    cats.append(c)
        return [c for c in cats if c not in exclude]

    if cols is None:
        cat_cols = _cat_columns(df, include_low_card_numeric, max_unique_for_numeric)
    else:
        cat_cols = [c for c in cols if c in df.columns]
        if not cat_cols:
            print("⚠️ В списке нет существующих колонок — беру все категориальные из df.")
            cat_cols = _cat_columns(df, include_low_card_numeric, max_unique_for_numeric)

    # расчёт
    rows, n = [], len(df)
    for c in cat_cols:
        s = df[c]
        freq = s.value_counts(dropna=False)
        n_unique = int(freq.shape[0])
        n_missing = int(s.isna().sum())

        if n_unique > 0:
            top_val = freq.index[0]
            top_cnt = int(freq.iloc[0])
            top_share = (top_cnt / n * 100) if n > 0 else np.nan
        else:
            top_val, top_cnt, top_share = np.nan, 0, np.nan

        rare_mask = (freq / n) < rare_threshold
        n_rare_cats = int(rare_mask.sum())
        n_rare_rows = int(freq[rare_mask].sum())
        share_rare_rows = (n_rare_rows / n * 100) if n > 0 else np.nan

        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "n_unique": n_unique,
            "missing": n_missing,
            "top": top_val,
            "top_count": top_cnt,
            "top_share (%)": round(top_share, 2),
            f"rare_cats (<{int(rare_threshold*100)}%)": n_rare_cats,
            "rare_rows_share (%)": round(share_rare_rows, 2),
        })

    table = pd.DataFrame(rows)
    if keep_order and cols is not None:
        table["__order__"] = range(len(table))
        table = table.sort_values("__order__").drop(columns="__order__")
    else:
        table = table.sort_values(["n_unique", "column"])
    table = table.reset_index(drop=True)

    # показ/возврат
    if show:
        print(title)
        try:
            from IPython.display import display
            display(table)
        except Exception:
            print(table)

    if return_df:
        return table

    return None

# ---------- 2) Графики распределений (внутри df) ----------
def plot_top_bar(df, col, top_n=10, width=950, height=550, title=None):
    if col not in df.columns:
        print(f"⚠️ Колонка '{col}' отсутствует в текущем df. Пропускаю.")
        return
    freq = df[col].value_counts(dropna=False).head(top_n)
    d = pd.DataFrame({col: freq.index.astype(str), "count": freq.values})
    d["share (%)"] = d["count"] / len(df) * 100
    fig = px.bar(
        d, x="count", y=col, orientation="h",
        title=title or f"Top-{top_n} {col}",
        text=d["share (%)"].round(1).astype(str) + "%",
        width=width, height=height
    )
    fig.update_traces(marker_line=dict(width=1.5, color="black"))
    fig.update_layout(yaxis_categoryorder="total ascending")
    fig.show()

def plot_pie_small(df, col, max_unique=5, width=750, height=500, title=None):
    if col not in df.columns:
        print(f"⚠️ Колонка '{col}' отсутствует в текущем df. Пропускаю pie.")
        return
    freq = df[col].value_counts(dropna=False)
    if freq.shape[0] > max_unique:
        print(f"⚠️ {col}: уникальных значений > {max_unique}, pie не строим.")
        return
    d = pd.DataFrame({col: freq.index.astype(str), "count": freq.values})
    fig = px.pie(d, names=col, values="count", title=title or f"{col} — pie", width=width, height=height)
    fig.show()

def plot_treemap(df, col, top_n=30, width=950, height=600, title=None):
    if col not in df.columns:
        print(f"⚠️ Колонка '{col}' отсутствует в текущем df. Пропускаю treemap.")
        return
    freq = df[col].value_counts(dropna=False).head(top_n)
    d = pd.DataFrame({col: freq.index.astype(str), "count": freq.values})
    fig = px.treemap(d, path=[col], values="count", title=title or f"{col} — treemap (Top-{top_n})", width=width, height=height)
    fig.show()

# ---------- 3) Crosstab / Heatmap (внутри df) ----------
def crosstab_percent(df, row_col, col_col, normalize="index"):
    """
    Возвращает нормализованную (%) кросс-таблицу для ДВУХ колонок в текущем df.
    normalize = 'index' (по строкам), 'columns', 'all', None
    """
    for c in (row_col, col_col):
        if c not in df.columns:
            raise KeyError(f"Колонка '{c}' отсутствует в текущем df.")
    ct = pd.crosstab(df[row_col], df[col_col], normalize=normalize) * 100
    return ct.round(2)

def plot_heatmap_crosstab(df, row_col, col_col, normalize="index", width=1000, height=650, title=None):
    if (row_col not in df.columns) or (col_col not in df.columns):
        print(f"⚠️ Для heatmap нужны обе колонки: '{row_col}' и '{col_col}' в текущем df.")
        return
    ct = crosstab_percent(df, row_col=row_col, col_col=col_col, normalize=normalize)
    fig = px.imshow(
        ct,
        text_auto=True, color_continuous_scale="Blues",
        title=title or f"{row_col} × {col_col} (normalized by {normalize})",
        width=width, height=height
    )
    fig.update_layout(xaxis_title=col_col, yaxis_title=row_col)
    fig.show()
    return ct

def plot_stacked_bar(df, group_col, hue_col, top_groups=15, normalize=True, width=1050, height=650, title=None):
    """
    Стековая диаграмма распределения hue внутри group_col (только из текущего df).
    """
    if (group_col not in df.columns) or (hue_col not in df.columns):
        print(f"⚠️ Для stacked bar нужны обе колонки: '{group_col}' и '{hue_col}' в текущем df.")
        return
    freq = df[group_col].value_counts().head(top_groups).index
    d = df[df[group_col].isin(freq)].copy()
    ct = pd.crosstab(d[group_col], d[hue_col], normalize="index" if normalize else None)
    if normalize:
        ct = (ct * 100).round(1)
    ct = ct.reset_index().melt(id_vars=group_col, var_name=hue_col, value_name="value")
    fig = px.bar(
        ct, x=group_col, y="value", color=hue_col, barmode="stack",
        text=ct["value"].round(1).astype(str) + (["%"] * len(ct) if normalize else [""] * len(ct)),
        width=width, height=height,
        title=title or f"{group_col} × {hue_col} ({'%' if normalize else 'count'})"
    )
    fig.update_layout(xaxis_tickangle=-35)
    fig.show()

# ---------- 4) Числовые метрики по категориям ----------
def metric_by_category(df, cat_col, num_cols, aggs=("count", "mean", "median")):
    """
    Агрегированные метрики по категориальному признаку ТОЛЬКО из текущего df.
    """
    if cat_col not in df.columns:
        raise KeyError(f"Колонка '{cat_col}' отсутствует в текущем df.")
    num_cols_present = [c for c in list(num_cols) if c in df.columns]
    if not num_cols_present:
        raise KeyError("Нет ни одной числовой метрики из переданного списка в текущем df.")
    # observed=False — чтобы не было FutureWarning в будущих версиях pandas
    g = df.groupby(cat_col, observed=False)[num_cols_present].agg(aggs)
    g.columns = ["_".join([c] if isinstance(c, str) else list(c)).strip("_") for c in g.columns.values]
    return g.reset_index()

def plot_metric_bar(df, cat_col, value_col, agg="mean", top_n=15, width=1050, height=650, title=None):
    """
    Bar по одной метрике в разрезе категории (только из текущего df).
    """
    if (cat_col not in df.columns) or (value_col not in df.columns):
        print(f"⚠️ Для metric bar нужны '{cat_col}' и '{value_col}' в текущем df.")
        return
    g = df.groupby(cat_col)[value_col].agg(agg).sort_values(ascending=False).head(top_n).reset_index()
    fig = px.bar(
        g, x=value_col, y=cat_col, orientation="h",
        title=title or f"{value_col} ({agg}) by {cat_col}",
        text=g[value_col].round(2),
        width=width, height=height
    )
    fig.update_traces(marker_line=dict(width=1.5, color="black"))
    fig.update_layout(yaxis_categoryorder="total ascending")
    fig.show()

# ---------- 5) SAFE-обёртки ----------
def summarize_categorical_safe(
    df, cols=None, rare_threshold=0.01, show=True, return_df=False, title="📊 Сводка категориальных признаков:"
):
    """
    Безопасная сводка: используем только реально существующие столбцы.
    """
    if cols is None:
        real_cols = cat_columns(df)
    else:
        real_cols = [c for c in cols if c in df.columns]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print("⚠️ Отсутствуют колонки:", ", ".join(missing))
        if not real_cols:
            print("Нет найденных колонок — беру все категориальные по умолчанию.")
            real_cols = cat_columns(df)

    return summarize_categoricals(
        df,
        cols=real_cols,
        rare_threshold=rare_threshold,
        show=show,             # <- управляем показом тут
        return_df=return_df,   # <- и возвращением df
        title=title
    )

def plot_pie_small_safe(df, col, **kwargs):
    if col not in df.columns:
        print(f"⚠️ Колонка '{col}' не найдена — пропускаю pie.")
        return
    return plot_pie_small(df, col, **kwargs)

def plot_top_bar_safe(df, col, **kwargs):
    if col not in df.columns:
        print(f"⚠️ Колонка '{col}' не найдена — пропускаю bar.")
        return
    return plot_top_bar(df, col, **kwargs)

def plot_treemap_safe(df, col, **kwargs):
    if col not in df.columns:
        print(f"⚠️ Колонка '{col}' не найдена — пропускаю treemap.")
        return
    return plot_treemap(df, col, **kwargs)

# ---------- 6) Универсальный анализ датасета ----------
def analyze_dataset(df, name: str):
    """
    Универсальный анализ для одного датасета (spend, deals, calls, contacts).
    """
    from IPython.display import display

    print(f"\n{'='*25} {name.upper()} ANALYSIS {'='*25}\n")

    # 1) список колонок
    print("📌 Колонки в датасете:")
    print(list(df.columns))
    print("-" * 60)

    # 2) сводка категориальных — получаем df, показываем ОДИН раз
    summary = summarize_categorical_safe(df, show=False, return_df=True)
    print("📊 Сводка категориальных признаков:")
    display(summary)

    # 3) быстрые визы по ключевым колонкам
    if name.lower() == "spend":
        if "Source" in df.columns:
            plot_top_bar(df, "Source")
        if "Campaign" in df.columns:
            plot_treemap(df, "Campaign")
        if "Ad" in df.columns:
            plot_pie_small(df, "Ad", max_unique=10)

    elif name.lower() == "deals":
        if "Stage" in df.columns:
            plot_top_bar(df, "Stage")
        if "Product" in df.columns:
            plot_treemap(df, "Product")
        if "Quality" in df.columns:
            plot_pie_small(df, "Quality")

    elif name.lower() == "calls":
        if "Call Type" in df.columns:
            plot_pie_small(df, "Call Type")
        if "Manager Name" in df.columns:
            plot_top_bar(df, "Manager Name")
        if "Call Status" in df.columns:
            plot_treemap(df, "Call Status")

    elif name.lower() == "contacts":
        if "Country" in df.columns:
            plot_top_bar(df, "Country")
        if "City" in df.columns:
            plot_treemap(df, "City")
        if "Source" in df.columns:
            plot_pie_small(df, "Source")

    # 4) числовые метрики
    print("\n📈 Метрики по ключевым категориям:")
    try:
        if name.lower() == "spend" and "Source" in df.columns:
            num_cols = [c for c in ["Spend", "Clicks", "Impressions"] if c in df.columns]
            if num_cols:
                display(metric_by_category(df, "Source", num_cols).head())

        elif name.lower() == "deals" and "Stage" in df.columns:
            num_cols = [c for c in ["Offer Total Amount", "Initial Amount Paid", "SLA_seconds"] if c in df.columns]
            if num_cols:
                display(metric_by_category(df, "Stage", num_cols).head())

        elif name.lower() == "calls" and "Manager Name" in df.columns:
            num_cols = [c for c in ["Call Duration sec"] if c in df.columns]
            if num_cols:
                display(metric_by_category(df, "Manager Name", num_cols).head())

        elif name.lower() == "contacts":
            if "Country" in df.columns and "Contact ID" in df.columns:
                display(metric_by_category(df, "Country", ["Contact ID"], aggs=("count",)).head())
    except Exception as e:
        print("Не удалось показать метрики:", e)

    print(f"\n{'='*25} END OF {name.upper()} {'='*25}\n")
    return ""  # чтобы Jupyter не печатал `None`

# ---------- 7) PIE/TREEMAP гриды и быстрый комбайн ----------
def plot_pies_grid(
    df, cols=None, max_unique=6, n_cols=3, height_per_row=380, width=1100,
    title="Categorical Pie Grid"
):
    """
    Рисует сетку pie для набора категориальных колонок.
    Показывает только те колонки, где кол-во уникальных <= max_unique.
    """
    cand = cols or df.select_dtypes(include=["object","category"]).columns.tolist()
    cols_ok = [c for c in cand if c in df.columns and df[c].nunique(dropna=False) <= max_unique]

    if not cols_ok:
        print(f"⚠️ Нет колонок, подходящих под ограничение max_unique ≤ {max_unique} для pie.")
        return

    n_rows = ceil(len(cols_ok) / n_cols)
    fig = make_subplots(rows=n_rows, cols=n_cols, specs=[[{"type":"domain"}]*n_cols]*n_rows,
                        subplot_titles=cols_ok, vertical_spacing=0.12, horizontal_spacing=0.08)

    for i, col in enumerate(cols_ok, 1):
        r = (i-1)//n_cols + 1
        c = (i-1)%n_cols + 1
        vc = df[col].value_counts(dropna=False)
        labels = vc.index.to_series().astype(str).replace({"nan": "NaN"}).tolist()
        values = vc.values.tolist()

        fig.add_trace(
            go.Pie(labels=labels, values=values, textinfo="percent+label", showlegend=False,
                   hovertemplate="%{label}: %{value} (%{percent})<extra></extra>"),
            row=r, col=c
        )

    fig.update_layout(height=max(height_per_row*n_rows, 360), width=width,
                      title=title, margin=dict(t=70, l=40, r=40, b=40))
    fig.show()

def plot_treemaps_grid(
    df, cols=None, top_n=30, n_cols=2, height_per_row=520, width=1200,
    title="Categorical Treemap Grid"
):
    """
    Рисует сетку treemap для набора категориальных колонок.
    Для каждой колонки берёт Top-N наиболее частых значений.
    """
    cand = cols or df.select_dtypes(include=["object","category"]).columns.tolist()
    cols_ok = [c for c in cand if c in df.columns]

    if not cols_ok:
        print("⚠️ Нет валидных категориальных колонок для treemap.")
        return

    n_rows = ceil(len(cols_ok) / n_cols)
    fig = make_subplots(rows=n_rows, cols=n_cols, specs=[[{"type":"domain"}]*n_cols]*n_rows,
                        subplot_titles=cols_ok, vertical_spacing=0.09, horizontal_spacing=0.06)

    for i, col in enumerate(cols_ok, 1):
        r = (i-1)//n_cols + 1
        c = (i-1)%n_cols + 1
        vc = df[col].value_counts(dropna=False).head(top_n)
        labels = vc.index.to_series().astype(str).replace({"nan": "NaN"}).tolist()
        values = vc.values.tolist()

        fig.add_trace(
            go.Treemap(
                labels=labels,
                parents=[""]*len(labels),
                values=values,
                textinfo="label+value+percent entry",
                branchvalues="total",
                hovertemplate="%{label}<br>count=%{value}<br>%{percentEntry:.1%}<extra></extra>"
            ),
            row=r, col=c
        )

    fig.update_layout(height=max(height_per_row*n_rows, 420), width=width,
                      title=title, margin=dict(t=70, l=40, r=40, b=40))
    fig.show()

def quick_categorical_viz(
    df, cols=None, bar_top_n=15, pie_max_unique=6, treemap_top_n=30,
    show_bar=True, show_pie=True, show_treemap=True
):
    """
    Запускает комплект визуализаций для набора категориальных колонок:
    - бар-чарты Top-N (по каждому признаку, по очереди)
    - сетка pie (только колонки с кардинальностью ≤ pie_max_unique)
    - сетка treemap (Top-N)
    """
    cand = cols or df.select_dtypes(include=["object","category"]).columns.tolist()
    cols_ok = [c for c in cand if c in df.columns]

    if not cols_ok:
        print("⚠️ В df нет указанных категориальных колонок.")
        return

    if show_bar:
        for col in cols_ok:
            plot_top_bar(df, col, top_n=bar_top_n, title=f"Top-{bar_top_n}: {col}")

    if show_pie:
        plot_pies_grid(df, cols=cols_ok, max_unique=pie_max_unique,
                       title=f"Pie grid (≤ {pie_max_unique} уникальных)")

    if show_treemap:
        plot_treemaps_grid(df, cols=cols_ok, top_n=treemap_top_n,
                           title=f"Treemap grid (Top-{treemap_top_n})")

# ====== A) Утилита: агрегирование одной метрики по категории (в т.ч. mode) ======
def _agg_series_by_category(df, cat_col, value_col, agg="mean"):
    """
    Возвращает Series агрегата value_col по cat_col.
    Поддержка: mean, median, count, sum, mode (берём первый модальный, если их несколько).
    """
    if agg in ("mean", "median", "sum", "count"):
        s = df.groupby(cat_col)[value_col].agg(agg)
    elif agg == "mode":
        s = df.groupby(cat_col)[value_col].apply(
            lambda x: (x.mode().iloc[0] if not x.mode().empty else np.nan)
        )
    else:
        raise ValueError(f"Неподдерживаемый agg='{agg}'. Используй mean/median/sum/count/mode.")
    return s

# ====== B) Таблица mode по нескольким числовым ======
def metric_mode_by_category(df, cat_col, num_cols):
    """
    Считает mode для каждого числового столбца по категориям.
    Берём первый модальный (если несколько).
    Возвращает DataFrame: cat_col + <num>_mode.
    """
    if cat_col not in df.columns:
        raise KeyError(f"Колонка '{cat_col}' отсутствует в текущем df.")
    num_cols_present = [c for c in list(num_cols) if c in df.columns]
    if not num_cols_present:
        raise KeyError("Нет ни одной числовой метрики из переданного списка в текущем df.")

    out = pd.DataFrame({cat_col: df[cat_col].unique()}).sort_values(cat_col).reset_index(drop=True)
    frames = []
    for num in num_cols_present:
        s = df.groupby(cat_col)[num].apply(lambda x: (x.mode().iloc[0] if not x.mode().empty else np.nan))
        frames.append(s.rename(f"{num}_mode"))
    g = pd.concat(frames, axis=1).reset_index()
    return g

# ====== C) Обновлённый plot_metric_bar с поддержкой mode ======
def plot_metric_bar(df, cat_col, value_col, agg="mean", top_n=15, width=1050, height=650, title=None):
    """
    Bar по одной метрике в разрезе категории (поддержка mean/median/sum/count/mode).
    """
    if (cat_col not in df.columns) or (value_col not in df.columns):
        print(f"⚠️ Для metric bar нужны '{cat_col}' и '{value_col}' в текущем df.")
        return

    s = _agg_series_by_category(df, cat_col, value_col, agg=agg)
    g = s.sort_values(ascending=False).head(top_n).reset_index()
    g.columns = [cat_col, value_col]  # нормализуем имена

    fig = px.bar(
        g, x=value_col, y=cat_col, orientation="h",
        title=title or f"{value_col} ({agg}) by {cat_col}",
        text=g[value_col].round(2),
        width=width, height=height
    )
    fig.update_traces(marker_line=dict(width=1.5, color="black"))
    fig.update_layout(yaxis_categoryorder="total ascending")
    fig.show()

def run_all_categorical_charts(df, pie_max_unique=8, bar_top_n=15, treemap_top_n=30, prefix="DATASET"):
    cat_cols = cat_columns(df)  # из вашего тулкита
    for col in cat_cols:
        # Bar
        plot_top_bar(df, col, top_n=bar_top_n, title=f"{prefix}: Top {col}")

        # Pie (только если число уникальных не превышает лимит — это уже встроено в plot_pie_small)
        plot_pie_small(df, col, max_unique=pie_max_unique, title=f"{prefix}: {col} pie")

        # Treemap
        plot_treemap(df, col, top_n=treemap_top_n, title=f"{prefix}: {col} treemap")

def run_all_metrics_by_category(df, name="", aggs=("mean", "median", "mode")):
    """
    Для всех категориальных столбцов:
      - считает метрики по всем числовым (mean/median + отдельная таблица для mode),
      - строит bar-чарты для каждого (в т.ч. mode).
    Возвращает dict с результатами таблиц.
    """
    cat_cols = cat_columns(df)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not cat_cols or not num_cols:
        print(f"⚠️ В датасете {name} нет нужных столбцов (cats={len(cat_cols)}, nums={len(num_cols)})")
        return {}

    results = {}

    for cat in cat_cols:
        # 1) mean/median — одной таблицей через metric_by_category
        mm_aggs = tuple(a for a in aggs if a in ("mean", "median", "count", "sum"))
        if mm_aggs:
            try:
                tbl_mm = metric_by_category(df, cat, num_cols, aggs=mm_aggs)
                results[f"{name}_{cat}_mm"] = tbl_mm
            except Exception as e:
                print(f"⚠️ Таблица {mm_aggs} для {cat}: {e}")

        # 2) mode — отдельной таблицей
        if "mode" in aggs:
            try:
                tbl_mode = metric_mode_by_category(df, cat, num_cols)
                results[f"{name}_{cat}_mode"] = tbl_mode
            except Exception as e:
                print(f"⚠️ Таблица mode для {cat}: {e}")

        # 3) графики для каждого числового и каждого agg
        for num in num_cols:
            for agg in aggs:
                try:
                    plot_metric_bar(
                        df, cat_col=cat, value_col=num, agg=agg,
                        title=f"{name.upper()}: {agg.capitalize()} {num} by {cat}"
                    )
                except Exception as e:
                    print(f"⚠️ График {agg} для {cat} × {num}: {e}")

    return results

