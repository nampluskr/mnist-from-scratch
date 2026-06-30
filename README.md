# MNIST From Scratch

NumPy와 PyTorch로 MNIST 분류기를 구현하는 비교 시리즈이다.
동일한 폴더 구조와 인터페이스를 유지하여 프레임워크 간 구현 차이를 직접 비교할 수 있다.

## 1. 프로젝트

| 프로젝트 폴더 | 프레임워크 | conda 환경 |
|---|---|---|
| `mnist-numpy` | NumPy / CuPy | `numpy_py311`, `cupy_py311_cuda118` |
| `mnist-pytorch` | PyTorch | `torch_py311_cuda118` |

| 인자 | 허용 값 |
|---|---|
| `task` | `"multiclass"`, `"binary"`, `"regression"` |
| `model_type` | `"mlp"`, `"cnn"` |

## 2. 폴더 구조

```text
{project}/
├── experiments/
│   └── run.py
├── notebooks/
│   ├── binary/
│   ├── multiclass/
│   └── regression/
├── outputs/
│   ├── binary/
│   ├── multiclass/
│   └── regression/
├── scripts/
│   ├── config.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── visualize.py
└── src/
    ├── core/
    ├── data/
    ├── models/
    ├── nn/			(numpy only)
    ├── utils/
    └── wrappers/
```

| 폴더 | 역할 |
|---|---|
| `src/utils/` | 시드 설정, 학습 곡선 시각화, 모델/결과/예측 파일 I/O |
| `src/data/` | MNIST 로딩, Dataset, Dataloader, 전처리 Transform |
| `src/nn/` | 저수준 레이어, 활성화 함수 - forward/backward 수동 구현 (numpy only) |
| `src/models/` | MLP/CNN 아키텍처, 손실함수, 옵티마이저, 메트릭 |
| `src/wrappers/` | 태스크별 학습 래퍼 - multiclass, binary, regression |
| `src/core/` | 학습/평가/추론 루프, Factory, 공통 유틸 |
| `notebooks/` | 태스크별 실험 노트북 - mlp, cnn, factory 패턴 |
| `scripts/` | CLI 실행 스크립트 - train, evaluate, predict, visualize |
| `experiments/` | 실험 일괄 실행 - run.py --mode train/evaluate/predict/all |
| `outputs/` | 학습 결과 저장 - 모델 가중치, 예측 결과 |

## 3. `src`

```text
src/
├── core/
│   ├── common.py
│   ├── evaluator.py
│   ├── factory.py
│   ├── predictor.py
│   ├── trainer.py
│   └── visualizer.py
├── data/
│   ├── dataloader.py
│   ├── dataset.py
│   ├── mnist.py
│   └── transforms.py
├── models/
│   ├── cnn.py
│   ├── losses.py	(numpy only)
│   ├── metrics.py
│   ├── mlp.py
│   └── optimizers.py	(numpy only)
├── nn/			(numpy only)
│   ├── functional.py
│   └── modules.py
├── utils/
│   ├── helpers.py
│   └── io.py
└── wrappers/
    ├── base_wrapper.py
    ├── binary_classifier.py
    ├── multiclass_classifier.py
    └── regressor.py
```

### 3.1 `src/utils`

**`helpers.py`**

```python
def set_seed(seed): ...
def plot_history(history): ...
```

> **pytorch** `set_seed` 에 `random`, `torch`, `torch.cuda` 시드 추가

**`io.py`**

```python
def save_model(model, checkpoint): ...
def load_model(model, checkpoint): ...
def save_json(data, save_dir, filename): ...
def load_json(load_dir, filename): ...
def save_csv(data, save_dir, filename): ...
def load_csv(load_dir, filename): ...
```

> **numpy** `save_model` / `load_model`: `.npz` 포맷, CuPy 배열 지원
> **pytorch** `save_model` / `load_model`: `.pth` 포맷, `model.state_dict()` 사용

### 3.2 `src/data`

**`mnist.py`**

```python
def load_images(split, data_dir): ...
def load_labels(split, data_dir, onehot=False): ...
```

**`dataset.py`**

```python
class Dataset:
    def __init__(self, images, labels=None, transform=None, target_transform=None): ...
    def __len__(self): ...
    def __getitem__(self, idx): ...
```

> **pytorch** `class Dataset(TorchDataset)` - `torch.utils.data.Dataset` 상속

**`dataloader.py`**

```python
class Dataloader:
    def __init__(self, split, dataset, batch_size=32, seed=42): ...
    def __len__(self): ...
    def __iter__(self): ...
```

> **pytorch** `class Dataloader(TorchDataLoader)` - `torch.utils.data.DataLoader` 상속

**`transforms.py`**

```python
class Compose:
    def __init__(self, transforms): ...
    def __call__(self, x): ...

class Rescale:
    def __init__(self, scale=1/255.0): ...
    def __call__(self, x): ...

class Normalize:
    def __init__(self, mean, std): ...
    def __call__(self, x): ...

class Flatten:
    def __call__(self, x): ...

class Reshape:
    def __init__(self, shape): ...
    def __call__(self, x): ...

class OneHot:
    def __init__(self, num_classes=10): ...
    def __call__(self, x): ...

class Binarize:
    def __call__(self, x): ...

class Regress:
    def __call__(self, x): ...

class Denormalize:
    def __init__(self, mean, std): ...
    def __call__(self, x): ...   # x * std + mean

class ToImage:
    def __init__(self, height=28, width=28): ...
    def __call__(self, x): ...   # -> (H, W) numpy
```

> **공통 추가** `Denormalize`, `ToImage` - 양쪽 프로젝트 모두에 있음

> **pytorch (torchvision 대체)** `Compose`, `Rescale`, `Normalize` -> `torchvision.transforms.Compose`, `ToTensor`, `Normalize`

> **pytorch (커스텀 추가)** `ToFloat`, `ToLong` - `torch.as_tensor` 변환 전용

### 3.3 `src/nn` (numpy 전용)

**`modules.py`**

```python
class Module: ...
class Sequential(Module): ...
class Linear(Module): ...
class Sigmoid(Module): ...
class ReLU(Module): ...
class Conv2d(Module): ...
class MaxPool2d(Module): ...
class Flatten(Module): ...
class Dropout(Module): ...
```

**`functional.py`**

```python
def sigmoid(x): ...
def softmax(x): ...
def relu(x): ...
def identity(x): ...
```

### 3.4 `src/models`

**`mlp.py`**

```python
class MLP(Module):
    def __init__(self, in_features, out_features, hidden=[256, 128], dropout_p=0.0): ...
    def forward(self, x): ...
    def backward(self, dout): ...
    def train(self): ...
    def eval(self): ...
```

> **pytorch** `class MLP(nn.Module)` - `backward`, `train`, `eval` 없음 (autograd 및 `nn.Module` 기본 제공)

**`cnn.py`**

```python
class CNN(Module):
    def __init__(self, in_channels, out_features, dropout_p=0.0, xp=np): ...
    def forward(self, x): ...
    def backward(self, dout): ...
    def train(self): ...
    def eval(self): ...
```

> **pytorch** `class CNN(nn.Module)` - `xp`, `backward`, `train`, `eval` 없음 (autograd 및 `nn.Module` 기본 제공)

**`losses.py`** (numpy only)

```python
def cross_entropy(logits, targets): ...
def cross_entropy_grad(logits, targets): ...
def binary_cross_entropy(logits, targets): ...
def binary_cross_entropy_grad(logits, targets): ...
def mse(preds, targets): ...
def mse_grad(preds, targets): ...
```

**`optimizers.py`** (numpy only)

```python
class SGD:
    def __init__(self, model, lr=0.01): ...
    def step(self): ...

class Adam:
    def __init__(self, model, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8): ...
    def step(self): ...
```

**`metrics.py`**

```python
def accuracy(logits, targets): ...
def binary_accuracy(logits, targets): ...
def r2_score(preds, targets): ...
```

> **numpy** targets: one-hot (accuracy), bool array (binary_accuracy)
> **pytorch** targets: int64 tensor (accuracy), bool tensor (binary_accuracy)

### 3.5 `src/wrappers`

**`base_wrapper.py`**

```python
class BaseWrapper:
    def __init__(self, model, optimizer=None): ...
    def train_step(self, x, y): ...
    def eval_step(self, x, y): ...
    def predict_step(self, x): ...
```

**`multiclass_classifier.py`**

```python
class MulticlassClassifier(BaseWrapper):
    def __init__(self, model, optimizer=None): ...
    def predict_step(self, x): ...   # -> (N,) int (argmax)
```

**`binary_classifier.py`**

```python
class BinaryClassifier(BaseWrapper):
    def __init__(self, model, optimizer=None): ...
    def predict_step(self, x): ...   # -> (N,) int (threshold 0.5)
```

**`regressor.py`**

```python
class Regressor(BaseWrapper):
    def __init__(self, model, optimizer=None): ...
    def predict_step(self, x): ...   # -> (N,) float (flatten)
```

> **pytorch** `BaseWrapper.__init__` 에 `device=None` 추가, `device` 자동 감지, `optimizer` 기본값 Adam

> **numpy** `BaseWrapper.__init__` 에 `xp=np` 추가 (`xp`: numpy 또는 cupy), `optimizer` 기본값 Adam

### 3.6 `src/core`

**`common.py`**

```python
def to_batch(x, y=None): ...
def format_result(result): ...
```

> **pytorch** `to_batch` 에서 `torch.Tensor` 변환

**`factory.py`**

```python
def get_inverse_transform(model_type): ...   # -> ToImage()
def get_transform(model_type): ...
def get_target_transform(task): ...
def get_dataset(split, task, model_type, data_dir): ...
def get_dataloader(split, task, model_type, data_dir, labeled=True, batch_size=32, seed=42): ...
def get_model(task, model_type): ...
def get_wrapper(task, model_type, optimizer=None, device=None): ...   # pytorch: device=None / numpy: xp=np
def get_samples(split, task, model_type, data_dir,
                indices=None, num_samples=None, shuffle=False, seed=42, labeled=True): ...
```

`get_samples` 사용법:

```python
# 인덱스 지정
images, labels = get_samples("test", task, model_type, data_dir, indices=[1, 3, 5])

# 개수 지정 (앞에서)
images, labels = get_samples("test", task, model_type, data_dir, num_samples=10)

# 개수 지정 + 셔플
images, labels = get_samples("test", task, model_type, data_dir, num_samples=10, shuffle=True)
```

**`trainer.py`**

```python
class Trainer:
    def __init__(self, wrapper, output_dir=None): ...
    def train(self, dataloader): ...
    def evaluate(self, dataloader): ...
    def fit(self, train_loader, valid_loader=None, max_epochs=10): ...
    def save(self, history, output_dir=None): ...
```

**`evaluator.py`**

```python
class Evaluator:
    def __init__(self, wrapper, output_dir=None): ...
    def evaluate(self, dataloader): ...
    def save(self, result, output_dir=None): ...
```

**`predictor.py`**

```python
class Predictor:
    def __init__(self, wrapper, output_dir=None): ...
    def predict(self, dataloader): ...
    def save(self, preds, output_dir=None): ...
```

**`visualizer.py`**

```python
class Visualizer:
    def __init__(self, wrapper, output_dir=None, ncols=5, inverse_transform=None): ...
    def show_step(self, images, labels=None): ...
    def save_step(self, images, labels=None, output_dir=None, filename="pred.png"): ...
    def show(self, dataloader): ...
    def save(self, dataloader, output_dir=None): ...
```

## 4. `scripts`

```text
scripts/
├── config.py
├── evaluate.py
├── predict.py
├── train.py
└── visualize.py
```

네 스크립트는 두 프로젝트에서 동일한 인수와 동작을 제공한다.
공통 설정과 인수 파서는 `config.py`에 정의하고, 각 스크립트는 이를 그대로 사용한다.

### 4.1 `config.py`

```python
DEFAULTS = {
    "data_dir": "/mnt/d/datasets/mnist",
    "output_dir": "outputs",
    "seed": 42,
    "num_samples": 128,
    "task": "multiclass",
    "model_type": "mlp",
    "batch_size": 32,
    "max_epochs": 10,
}
def get_experiment(cfg): ...  # task_modeltype_bsN_epM 형식
def parse_args(): ...         # 모든 스크립트가 공유하는 ArgumentParser
```

### 4.2 인수 (`parse_args`)

| 인수 | 타입 | 기본값 | 설명 |
|---|---|---|---|
| `--task` | str | `multiclass` | `multiclass`, `binary`, `regression` |
| `--model_type` | str | `mlp` | `mlp`, `cnn` |
| `--device` | str | `None` | 생략 시 자동선택, `cpu` = CPU 강제, `gpu` = GPU 강제 |
| `--batch_size` | int | `32` | 배치 크기 |
| `--max_epochs` | int | `10` | 학습 에폭 수 |
| `--save` | flag | `False` | 결과 저장 여부 |
| `--visualize` | flag | `False` | 시각화 실행 여부 |
| `--num_samples` | int | `128` | 시각화 샘플 수 |
| `--checkpoint` | str | `None` | 체크포인트 경로 (None 이면 자동 계산) |
| `--output_dir` | str | `None` | 결과 저장 경로 |

> `data_dir`, `seed` 는 CLI 인수가 아닌 DEFAULTS 에서 직접 읽는다.

### 4.3 `train.py`

```python
def main(): ...   # checkpoint 경로는 output_dir/{task}/{exp_name}/model.* 로 자동 계산
```

```
python scripts/train.py
python scripts/train.py --task multiclass --model_type mlp --max_epochs 10
python scripts/train.py --task multiclass --model_type mlp --save
```

### 4.4 `evaluate.py`

```python
def main(): ...   # checkpoint=None 이면 output_dir/{task}/{exp_name}/model.* 로 자동 계산
```

```
python scripts/evaluate.py
python scripts/evaluate.py --task multiclass --model_type mlp --checkpoint outputs/multiclass/mlp.npz
```

### 4.5 `predict.py`

```python
def main(): ...   # checkpoint=None 이면 output_dir/{task}/{exp_name}/model.* 로 자동 계산
```

```
python scripts/predict.py
python scripts/predict.py --task multiclass --model_type mlp --checkpoint outputs/multiclass/mlp.npz
```

### 4.6 `visualize.py`

```python
def main(): ...   # checkpoint=None 이면 output_dir/{task}/{exp_name}/model.* 로 자동 계산
```

```
python scripts/visualize.py
python scripts/visualize.py --task multiclass --model_type mlp --num_samples 128
python scripts/visualize.py --task multiclass --model_type mlp --save
python scripts/visualize.py --task multiclass --model_type mlp --checkpoint outputs/multiclass/mlp.npz --save
```

## 5. `experiments`

```text
experiments/
└── run.py
```

`CONFIGS` 리스트에 정의된 설정을 순서대로 `scripts/` 를 subprocess 로 호출하여 일괄 실행한다.
`get_experiment` 는 `scripts/config.py` 에서 임포트한다.
checkpoint 경로 계산과 출력 폴더 생성은 `scripts/train.py` 가 담당하므로 experiments 에서는 처리하지 않는다.

### `exp_name` / checkpoint 경로 규칙

```python
# scripts/config.py
get_experiment(cfg)  # -> "multiclass_mlp_bs32_ep10"
# checkpoint: output_dir/{task}/{exp_name}/model.pth (pytorch) 또는 model.npz (numpy)
```

### `run.py`

```python
MODES = ["train", "evaluate", "predict", "visualize"]

def run(mode, configs): ...
```

```
python experiments/run.py --mode train
python experiments/run.py --mode evaluate
python experiments/run.py --mode predict
python experiments/run.py --mode visualize
python experiments/run.py --mode all
python experiments/run.py               # --mode all 과 동일
```
