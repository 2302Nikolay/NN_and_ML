# -*- coding: utf-8 -*-
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn, scipy
from IPython.display import display

# Данные остаются в существующем проекте.
ROOT = Path('/home/nik/Desktop/Нейронные_сети_и_МО/Практика')
NOTEBOOK_DIR = Path('/home/nik/Desktop/Нейронные_сети_и_МО/Лабораторные_работы/Lab_02/Ноутбуки')
RAW = ROOT / 'data/rcaeval'
source = json.loads((RAW / 'source.json').read_text())
for filename, expected in source['local_files_sha256'].items():
    assert hashlib.sha256((RAW / filename).read_bytes()).hexdigest() == expected
df = pd.read_parquet(RAW / 'metrics.parquet')
inject = int((RAW / 'inject_time.txt').read_text())
features = ['checkoutservice_cpu', 'checkoutservice_mem',
            'checkoutservice_latency-50', 'checkoutservice_socket']
labels = ['CPU', 'Память', 'Задержка latency-50', 'Socket']
X = df[features].replace([np.inf, -np.inf], np.nan)
period = (df['time'].to_numpy() >= inject).astype(int)
SEED = 17
np.random.seed(SEED)
sns.set_theme(style='whitegrid', font='DejaVu Sans', font_scale=1.05)
versions = {'Python': platform.python_version(), 'NumPy': np.__version__,
            'pandas': pd.__version__, 'SciPy': scipy.__version__,
            'scikit-learn': sklearn.__version__,
            'Matplotlib': plt.matplotlib.__version__, 'Seaborn': sns.__version__}
print('Сценарий:', source['case'])
print('Строк:', len(df), '; метрик:', len(df.columns)-1)
print('До / после:', np.bincount(period).tolist())
print('Пропуски: во всех метриках', int(df.drop(columns='time').isna().sum().sum()),
      '; в выбранных', int(X.isna().sum().sum()))

REPORT = NOTEBOOK_DIR / 'Результаты'
FIGURES = REPORT / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
(REPORT / 'versions.json').write_text(json.dumps(versions, ensure_ascii=False, indent=2))
print(json.dumps(versions, ensure_ascii=False, indent=2))
# Проверки небольших операций проверяют работоспособность импортов.
assert np.arange(6).reshape(2, 3).sum() == 15
assert pd.DataFrame({'x': [1, 2, 3]}).x.mean() == 2
print('NumPy и pandas: проверки пройдены')
display(X.head())

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
import joblib

toy = np.array([[1., 10.], [3., np.nan], [5., 30.]])
toy_filled = SimpleImputer(strategy='median').fit_transform(toy)
assert toy_filled[1, 1] == 20.
print('Учебная матрица после заполнения:\n', toy_filled)

preprocess = Pipeline([('fill', SimpleImputer(strategy='median')),
                       ('scale', StandardScaler())])
scaled = preprocess.fit_transform(X)
assert np.isfinite(scaled).all()
assert np.allclose(scaled.mean(axis=0), 0, atol=1e-10)
assert np.allclose(scaled.std(axis=0), 1)
stats = X.describe().T
stats['missing'] = X.isna().sum()
stats['scaled_mean'] = scaled.mean(axis=0)
stats['scaled_std'] = scaled.std(axis=0)
stats.to_csv(REPORT / 'statistics.csv')
display(stats)
print('После подготовки:', scaled.shape,
      '; средние:', np.round(scaled.mean(axis=0), 8),
      '; стандартные отклонения:', np.round(scaled.std(axis=0), 8))

pca = PCA(n_components=2, svd_solver='full')
projection = pca.fit_transform(scaled)
kmeans = KMeans(n_clusters=2, random_state=SEED, n_init=20)
clusters = kmeans.fit_predict(scaled)
cross = pd.crosstab(pd.Series(period, name='Период'),
                    pd.Series(clusters, name='Кластер'))
cross.to_csv(REPORT / 'cluster_period.csv')
sil = float(silhouette_score(scaled, clusters))
ari = float(adjusted_rand_score(period, clusters))
summary = {'rows': len(df), 'metrics': len(df.columns)-1,
           'missing_all': int(df.drop(columns='time').isna().sum().sum()),
           'missing_selected': int(X.isna().sum().sum()),
           'pca_variance': pca.explained_variance_ratio_.tolist(),
           'pca_total': float(pca.explained_variance_ratio_.sum()),
           'silhouette': sil, 'ARI': ari,
           'cross': cross.to_dict(), 'cluster_sizes': np.bincount(clusters).tolist()}
(REPORT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
pd.DataFrame({'time': df.time, 'period': period, 'cluster': clusters,
              'PC1': projection[:, 0], 'PC2': projection[:, 1]}).to_csv(REPORT / 'projection.csv', index=False)
joblib.dump({'preprocess': preprocess, 'pca': pca, 'kmeans': kmeans}, REPORT / 'preprocessing.joblib')
restored = joblib.load(REPORT / 'preprocessing.joblib')
assert np.array_equal(restored['kmeans'].predict(restored['preprocess'].transform(X)), clusters)
print('PCA, доли дисперсии:', np.round(pca.explained_variance_ratio_, 6))
print(f'Суммарная доля PCA: {summary["pca_total"]:.6f}')
print(f'Silhouette: {sil:.6f}; ARI с периодом: {ari:.6f}')
print('Таблица период / кластер:\n', cross.to_string())
print('Повторная загрузка преобразователей: ответы совпали')

fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
minutes = (df.time.to_numpy() - inject) / 60
for i, ax in enumerate(axes.flat):
    ax.plot(minutes, X.iloc[:, i], linewidth=1)
    ax.axvline(0, color='red', linestyle='--', label='Внесение нагрузки')
    ax.set(xlabel='Минуты относительно сбоя', ylabel=labels[i])
axes[0, 0].legend(fontsize=8)
fig.savefig(FIGURES / '01_metrics.png', dpi=160)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
axes[0].boxplot([X[c].dropna() for c in features], tick_labels=['CPU', 'Память', 'Задержка', 'Socket'])
axes[0].set(title='Исходные масштабы', ylabel='Исходные единицы')
axes[1].boxplot([scaled[:, j] for j in range(4)], tick_labels=['CPU', 'Память', 'Задержка', 'Socket'])
axes[1].set(title='После StandardScaler', ylabel='Стандартизованное значение')
fig.savefig(FIGURES / '02_scaling.png', dpi=160)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for group in [0, 1]:
    mask = period == group
    axes[0].scatter(projection[mask, 0], projection[mask, 1], s=10, alpha=.5,
                    label=['До внесения', 'После внесения'][group])
    mask = clusters == group
    axes[1].scatter(projection[mask, 0], projection[mask, 1], s=10, alpha=.5,
                    label=f'Кластер {group}')
for ax in axes:
    ax.set(xlabel='Первая главная компонента', ylabel='Вторая главная компонента')
    ax.legend(fontsize=8)
axes[0].set_title('Известный период'); axes[1].set_title('Кластеры без меток периода')
fig.savefig(FIGURES / '03_pca_clusters.png', dpi=160)
plt.show()
