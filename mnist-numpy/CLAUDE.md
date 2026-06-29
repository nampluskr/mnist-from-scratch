# CLAUDE.md

이 파일은 `mnist-numpy` 프로젝트에서 작업할 때 따르는 지침이다.

## 1. 프로젝트 목적

NumPy와 CuPy만으로 MNIST 분류기를 구현한다.
activations, layers, losses, optimizers를 모두 수동으로 구현하여 딥러닝 연산의 내부 동작을 확인하는 것이 목적이다.

## 2. 프로젝트 구조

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
│   ├── losses.py
│   ├── metrics.py
│   ├── mlp.py
│   └── optimizers.py
├── nn/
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

scripts/
├── config.py
├── evaluate.py
├── predict.py
├── train.py
└── visualize.py

experiments/
└── run.py

notebooks/
├── binary/
├── multiclass/
└── regression/

outputs/
├── binary/
├── multiclass/
└── regression/
```

## 3. 실행 환경

| 모델 | conda 환경 | 실행 예시 |
|---|---|---|
| MLP (CPU) | `numpy_py311` | `conda run -n numpy_py311 python scripts/train.py` |
| CNN (GPU) | `cupy_py311_cuda118` | `conda run -n cupy_py311_cuda118 python scripts/train.py` |

## 4. 구현 규칙

### 연산 백엔드

- CPU 모델(MLP): `numpy` 사용
- GPU 모델(CNN): `cupy` 사용 (`import cupy as cp`)
- 두 백엔드를 한 모델 안에서 섞어 사용하지 않는다.
- `torch`, `tensorflow`, `jax` 등 외부 딥러닝 프레임워크를 import하지 않는다.

### `src/nn/` 구현 규칙

- `functional.py`, `modules.py`는 forward와 backward를 모두 수동으로 구현한다.
- autograd를 사용하지 않는다. 그래디언트를 직접 계산하고 저장한다.

### `src/models/optimizers.py` 구현 규칙

- SGD, Adam 등 옵티마이저를 수동으로 구현한다.
- 파라미터 갱신 수식을 직접 작성한다.

### 저장 포맷

- 모델 파라미터: `.npz`
- `src/utils/io.py`의 `save_model`, `load_model`을 통해서만 저장·로드한다.

