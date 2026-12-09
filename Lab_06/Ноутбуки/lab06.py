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
NOTEBOOK_DIR = Path('/home/nik/Desktop/Нейронные_сети_и_МО/Лабораторные_работы/Lab_06/Ноутбуки')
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

import torch, gc, copy
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

REPORT = NOTEBOOK_DIR / 'Результаты'
FIGURES = REPORT / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.set_printoptions(precision=4, linewidth=90)
versions['PyTorch'] = torch.__version__
versions['CUDA_available'] = torch.cuda.is_available()
(REPORT / 'versions.json').write_text(json.dumps(versions, ensure_ascii=False, indent=2))
print(json.dumps(versions, ensure_ascii=False, indent=2))
exercise = {'cuda_available': torch.cuda.is_available()}

a = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
b = torch.arange(12, dtype=torch.float32)
c = b.reshape(2, 2, 3)
print('a =\n', a, '\nb =', b, '\nc =\n', c)
print('Формы:', tuple(a.shape), tuple(b.shape), tuple(c.shape))
print('Первый столбец a:', a[:, 0])
assert c.shape == (2, 2, 3)
assert torch.equal(a[:, 0], torch.tensor([1., 5., 9.]))
exercise['task1_first_column'] = a[:, 0].tolist()

a = torch.arange(1, 11, dtype=torch.float32).reshape(5, 2)
b = torch.linspace(2, 11, 10).reshape(1, 10)
c = b.reshape_as(a)
operations = {'add': torch.add(a, c), 'sub': torch.sub(a, c),
              'mul': torch.mul(a, c), 'div': torch.div(a, c),
              'pow': torch.pow(a, 2)}
for name, value in operations.items():
    print(name, '=\n', value)
assert torch.allclose(operations['div'], a / c)
print('Транспонирование:', tuple(a.T.shape))
print('a.T @ a =\n', torch.matmul(a.T, a))
print('Скалярное произведение:', torch.dot(a[0], c[0]).item())
exercise['task2_div_first_row'] = operations['div'][0].tolist()

torch.manual_seed(SEED)
images = torch.rand((100, 780, 780, 3), dtype=torch.float32)
first = images[0].clone()
mean_image = images.mean(dim=0)
mean_channels = images.mean(dim=3)
print('Исходная форма:', tuple(images.shape))
print('Память тензора, байт:', images.numel() * images.element_size())
print('Среднее по первой оси:', tuple(mean_image.shape))
print('Среднее по четвёртой оси:', tuple(mean_channels.shape))
print('Первые значения средних:', mean_image[0, 0], mean_channels[0, 0, :3])
assert mean_image.shape == (780, 780, 3)
assert mean_channels.shape == (100, 780, 780)
assert torch.allclose(mean_channels[0], first.mean(dim=2))
exercise['task3_bytes'] = images.numel() * images.element_size()
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout='constrained')
axes[0].imshow(first.numpy()); axes[0].set_title('Первое RGB-изображение')
axes[1].imshow(mean_image.numpy()); axes[1].set_title('Среднее 100 изображений')
axes[2].imshow(mean_channels[0].numpy(), cmap='gray', vmin=0, vmax=1)
axes[2].set_title('Среднее трёх каналов')
for ax in axes: ax.axis('off')
fig.savefig(FIGURES / '01_tensor_images.png', dpi=160)
plt.show()
del images, mean_channels, mean_image, first
gc.collect()

def forward_numpy(X, w):
    return 1. / (1. + np.exp(-(w[0] + X @ w[1:])))

def forward_pass(X, w):
    # Смещение входит в w, как указано в методичке.
    return torch.sigmoid(w[0] + X @ w[1:])

xn = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
wn = np.array([-.5, 1., 2.])
pt = forward_pass(torch.tensor(xn), torch.tensor(wn))
np_answer = forward_numpy(xn, wn)
max_error = float(np.max(np.abs(pt.numpy() - np_answer)))
print('NumPy:', np_answer)
print('PyTorch:', pt)
print('Максимальное расхождение:', max_error)
assert np.allclose(pt.numpy(), np_answer, atol=1e-12)
exercise['task4_max_error'] = max_error
exercise['task4_output'] = pt.tolist()
xx = torch.linspace(-6, 6, 200).reshape(-1, 1)
fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
ax.plot(xx.numpy(), forward_pass(xx, torch.tensor([0., 1.])).numpy())
ax.set(xlabel='Вход x', ylabel='Выход нейрона', title='Сигмоида при w0=0, w1=1')
fig.savefig(FIGURES / '02_sigmoid.png', dpi=160)
plt.show()

torch.manual_seed(SEED)
a = torch.empty(2, 3, 4).uniform_()
b = torch.empty(1, 8, 3).uniform_()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ad, bd = a.to(device), b.to(device)
try:
    ad + bd
except RuntimeError as err:
    shape_error = str(err)
    print('Ожидаемая ошибка исходных форм:', shape_error)
else:
    raise AssertionError('Ожидалась несовместимость размеров')
c_device = bd.reshape_as(ad)
print('Устройство:', device)
print('Сумма после reshape:\n', ad + c_device)
print('Разность после reshape:\n', ad - c_device)

ac = ad.cpu().detach()
c = c_device.cpu().detach().clone().requires_grad_(True)
from torch.autograd import Variable
legacy = Variable(c.detach(), requires_grad=True)
assert isinstance(legacy, torch.Tensor)
L = torch.mean((c - ac) ** 2)
L.backward()
expected = 2 * (c.detach() - ac) / c.numel()
grad_error = float(torch.max(torch.abs(c.grad - expected)))
torch.testing.assert_close(c.grad, expected)
plain = c.detach()
print('L =', L.item())
print('Градиент dL/dc =\n', c.grad)
print('Ошибка относительно 2*(c-a)/24:', grad_error)
print('Извлечённый тензор:', plain.dtype, 'requires_grad =', plain.requires_grad)
exercise.update(task5_device=str(device), task5_loss=L.item(),
                task5_grad_error=grad_error, task5_shape_error=shape_error)
(REPORT / 'exercises.json').write_text(json.dumps(exercise, ensure_ascii=False, indent=2))

groups = ((df.time.to_numpy() - df.time.iloc[0]) // 60).astype(int)
group_table = pd.DataFrame({'group': groups, 'period': period}).groupby('group').period.first()
dev_groups, test_groups = train_test_split(group_table.index.to_numpy(), test_size=.2,
    random_state=SEED, stratify=group_table.to_numpy())
train_groups, val_groups = train_test_split(dev_groups, test_size=.25,
    random_state=SEED, stratify=group_table.loc[dev_groups].to_numpy())
indices = {name: np.flatnonzero(np.isin(groups, ids))
           for name, ids in [('train', train_groups), ('val', val_groups), ('test', test_groups)]}
assert not (set(train_groups) & set(val_groups) or set(train_groups) & set(test_groups)
            or set(val_groups) & set(test_groups))
assert sum(len(v) for v in indices.values()) == len(df)
assert np.isfinite(X.to_numpy()).all()
xt = torch.tensor(X.to_numpy(), dtype=torch.float32)
yt = torch.tensor(period[:, None], dtype=torch.float32)
mean = xt[indices['train']].mean(dim=0)
std = xt[indices['train']].std(dim=0, correction=0).clamp_min(1e-8)
xz = (xt - mean) / std
split_table = pd.DataFrame([
    {'part': name, 'rows': len(ids), 'before': int((period[ids]==0).sum()),
     'after': int((period[ids]==1).sum()), 'groups': len(np.unique(groups[ids]))}
    for name, ids in indices.items()])
print(split_table.to_string(index=False))
split_table.to_csv(REPORT / 'split.csv', index=False)
membership = np.empty(len(df), dtype=object)
for name, ids in indices.items(): membership[ids] = name
pd.DataFrame({'time': df.time, 'group': groups, 'part': membership,
              'period': period}).to_csv(REPORT / 'membership.csv', index=False)

def make_model(kind):
    return (nn.Linear(4, 1) if kind == 'linear' else
            nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1)))

loss_fn = nn.BCEWithLogitsLoss()
history, candidates, states = [], [], {}
for kind in ['linear', 'mlp']:
    torch.manual_seed(SEED)
    model = make_model(kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=.03)
    best_loss, best_epoch, best_state = float('inf'), None, None
    for epoch in range(1, 301):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(xz[indices['train']]), yt[indices['train']])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            tl = loss_fn(model(xz[indices['train']]), yt[indices['train']]).item()
            vl = loss_fn(model(xz[indices['val']]), yt[indices['val']]).item()
        history.append({'kind': kind, 'epoch': epoch, 'train_BCE': tl, 'val_BCE': vl})
        if vl < best_loss:
            best_loss, best_epoch = vl, epoch
            best_state = copy.deepcopy(model.state_dict())
    states[kind] = best_state
    candidates.append({'kind': kind, 'best_epoch': best_epoch, 'val_BCE': best_loss})
candidate_table = pd.DataFrame(candidates).sort_values(['val_BCE', 'kind'])
candidate_table.to_csv(REPORT / 'candidates.csv', index=False)
history = pd.DataFrame(history)
history.to_csv(REPORT / 'history.csv', index=False)
chosen = candidate_table.iloc[0]
model = make_model(chosen['kind'])
model.load_state_dict(states[chosen['kind']]); model.eval()
print('Выбор только по подбору:\n', candidate_table.to_string(index=False))

# Единственная итоговая оценка после выбора модели и эпохи.
test_ids = indices['test']
with torch.no_grad():
    probabilities = torch.sigmoid(model(xz[test_ids])).numpy().ravel()
predictions = (probabilities >= .5).astype(int)
truth = period[test_ids]
majority = int(np.bincount(period[indices['train']]).argmax())
baseline = np.full(len(test_ids), majority)
cm = confusion_matrix(truth, predictions, labels=[0, 1])
summary = {'chosen': str(chosen['kind']), 'best_epoch': int(chosen['best_epoch']),
           'val_BCE': float(chosen['val_BCE']), 'test_rows': len(test_ids),
           'correct': int((predictions==truth).sum()),
           'accuracy': float(accuracy_score(truth, predictions)),
           'F1': float(f1_score(truth, predictions)),
           'baseline_accuracy': float(accuracy_score(truth, baseline)),
           'confusion': cm.tolist(), 'threshold': .5}
checkpoint = {'kind': str(chosen['kind']), 'state_dict': model.state_dict(),
              'mean': mean, 'std': std, 'features': features, 'threshold': .5}
torch.save(checkpoint, REPORT / 'period_model.pt')
saved = torch.load(REPORT / 'period_model.pt', map_location='cpu', weights_only=True)
reloaded = make_model(saved['kind']); reloaded.load_state_dict(saved['state_dict']); reloaded.eval()
with torch.no_grad():
    repeated = torch.sigmoid(reloaded((xt[test_ids]-saved['mean'])/saved['std'])).numpy().ravel()
assert np.array_equal(probabilities, repeated)
summary['reload_identical'] = True
(REPORT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
pd.DataFrame({'time': df.time.iloc[test_ids].to_numpy(), 'truth': truth,
              'probability': probabilities, 'prediction': predictions}).to_csv(REPORT / 'predictions.csv', index=False)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print('Повторная загрузка модели: вероятности побайтово совпадают')

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for kind in ['linear', 'mlp']:
    h = history[history.kind == kind]
    axes[0].plot(h.epoch, h.train_BCE, label=kind + ': обучение')
    axes[0].plot(h.epoch, h.val_BCE, linestyle='--', label=kind + ': подбор')
axes[0].set(xlabel='Эпоха', ylabel='BCE', title='Обучение двух моделей')
axes[0].legend(fontsize=8)
ConfusionMatrixDisplay(cm, display_labels=['До', 'После']).plot(ax=axes[1], colorbar=False, cmap='Blues')
axes[1].set(title='Итоговый тест', xlabel='Ответ модели', ylabel='Настоящий период')
fig.savefig(FIGURES / '03_training_test.png', dpi=160)
plt.show()

fig, ax = plt.subplots(figsize=(9, 3.5), layout='constrained')
ax.scatter((df.time.iloc[test_ids].to_numpy()-inject)/60, probabilities, s=12,
           c=truth, cmap='coolwarm', vmin=0, vmax=1)
ax.axhline(.5, linestyle='--', color='black', label='Фиксированный порог 0.5')
ax.axvline(0, linestyle=':', color='red', label='Внесение нагрузки')
ax.set(xlabel='Минуты относительно сбоя', ylabel='Вероятность периода «после»',
       title='Ответы на отложенных минутных группах')
ax.legend(fontsize=8)
fig.savefig(FIGURES / '04_predictions.png', dpi=160)
plt.show()
