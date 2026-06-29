---
tags: [project, numpy, cuda, DEV]
created: 2026-06-26
updated: 2026-06-26
---

# MNIST NumPy From Scratch

이 프로젝트는 NumPy와 CuPy만으로 MNIST 분류기를 구현하는 시리즈의 첫 번째 단계이다.
**NumPy/CuPy** → PyTorch → TensorFlow → JAX 순서로 이어지는 framework 비교 시리즈에 속한다.

## 1. task / model_type

| 인자 | 허용 값 |
|---|---|
| `task` | `"multiclass"`, `"binary"`, `"regression"` |
| `model_type` | `"mlp"`, `"cnn"` |

## 2. 프로젝트 구조

```text
src/
├── utils/
│   ├── helpers.py
│   └── io.py
├── data/
│   ├── mnist.py
│   ├── dataset.py
│   ├── dataloader.py
│   └── transforms.py
├── nn/                        <- numpy 전용
│   ├── functional.py
│   └── modules.py
├── models/
│   ├── mlp.py
│   ├── cnn.py
│   ├── losses.py              <- numpy 전용
│   ├── optimizers.py          <- numpy 전용
│   └── metrics.py
├── core/
│   ├── common.py
│   ├── factory.py
│   ├── trainer.py
│   ├── evaluator.py
│   ├── predictor.py
│   └── visualizer.py
└── wrappers/
    ├── base_wrapper.py
    ├── binary_classifier.py
    ├── multiclass_classifier.py
    └── regressor.py

scripts/
├── config.py
├── train.py
├── evaluate.py
├── predict.py
└── visualize.py

experiments/
└── run.py

notebooks/
├── multiclass/
├── binary/
└── regression/

outputs/
├── multiclass/
├── binary/
└── regression/
```

## 2. 전제 조건

이 문서는 다음 환경이 갖추어진 상태를 전제로 한다.

| 항목 | 기준 |
|---|---|
| 운영 환경 | WSL2 Linux |
| GPU | NVIDIA GeForce GTX 1080 Ti |
| Driver Version | 572.70 |
| Driver supported CUDA Version | 12.8 |
| 환경 관리자 | conda |
| Python 버전 | 3.11 |

`nvidia-smi` 명령이 정상적으로 동작하고 GPU가 인식되는 상태여야 한다.
CUDA 11.8 runtime은 driver의 하위 호환성으로 동작한다.

## 3. 생성할 Conda 환경

이 프로젝트에서 사용하는 conda 환경은 다음 두 개이다.

| 환경명 | Python | CUDA | 용도 |
|---|---:|---:|---|
| `numpy_py311` | 3.11 | - | CPU 기반 NumPy (MLP) |
| `cupy_py311_cuda118` | 3.11 | 11.8 | GPU 기반 CuPy (CNN) |

## 4. numpy_py311 환경 생성 및 설치

### 4.1. 환경 생성

```bash
conda create -n numpy_py311 python=3.11
conda activate numpy_py311
```

### 4.2. 공통 라이브러리 설치

```bash
pip install numpy pytest matplotlib jupyterlab ipykernel
```

### 4.3. Jupyter kernel 등록

```bash
python -m ipykernel install --user --name numpy_py311 --display-name "Python (numpy_py311)"
```

### 4.4. 설치 확인

```bash
python --version
python -c "import numpy; print(numpy.__version__)"
```

실제 확인된 출력은 다음과 같다.

| 항목 | 확인값 |
|---|---|
| Python version | `3.11.x` |
| `numpy.__version__` | `2.x.x` |

## 5. cupy_py311_cuda118 환경 생성 및 설치

### 5.1. 환경 생성

```bash
conda create -n cupy_py311_cuda118 python=3.11
conda activate cupy_py311_cuda118
```

### 5.2. 공통 라이브러리 설치

```bash
pip install numpy pytest matplotlib jupyterlab ipykernel
```

### 5.3. CuPy CUDA 11.8 설치

```bash
pip install cupy-cuda11x
```

### 5.4. Jupyter kernel 등록

```bash
python -m ipykernel install --user --name cupy_py311_cuda118 --display-name "Python (cupy_py311_cuda118)"
```

### 5.5. 설치 확인

```bash
python --version
python -c "import cupy; print(cupy.__version__); a = cupy.array([1, 2, 3]); print(a.device)"
```

실제 확인된 출력은 다음과 같다.

| 항목 | 확인값 |
|---|---|
| Python version | `3.11.x` |
| `cupy.__version__` | `13.x.x` |
| GPU 인식 여부 | `<CUDA Device 0>` |

## 6. 설치 후 검증 기록 항목

환경을 만든 뒤에는 다음 항목을 실험 로그에 기록한다.

| 기록 항목 | 확인 방법 | 해당 환경 |
|---|---|---|
| Python version | `python --version` | 전체 |
| NumPy version | `numpy.__version__` | 전체 |
| CuPy version | `cupy.__version__` | cupy_py311_cuda118 |
| GPU 인식 여부 | `cupy.array([]).device` | cupy_py311_cuda118 |
| conda 환경명 | 실험 결과에 반드시 병기 | 전체 |

검증 결과는 실험 로그 또는 환경 기록 문서에 보관한다.

## 7. 참고

관련 공식 문서는 다음과 같다. 실제 설치 직전 최신 내용을 다시 확인한다.

| 항목 | 출처 |
|---|---|
| CuPy install guide | https://docs.cupy.dev/en/stable/install.html |
| CuPy CUDA 11.x wheel | `pip install cupy-cuda11x` |

## 8. scripts 사용법

### evaluate.py

```text
python scripts/evaluate.py [--task TASK] [--model_type MODEL_TYPE]
                            [--batch_size N] [--checkpoint PATH]
                            [--output_dir DIR] [--save]
```

| 인수 | 기본값 | 설명 |
|---|---|---|
| `--task` | `multiclass` | `multiclass`, `binary`, `regression` |
| `--model_type` | `mlp` | `mlp`, `cnn` |
| `--batch_size` | `64` | 배치 크기 |
| `--checkpoint` | 자동 생성 | 모델 가중치 경로. 미지정 시 `outputs/{task}/{exp}/model.npz` |
| `--output_dir` | checkpoint 폴더 | 결과 저장 디렉터리 |
| `--save` | `False` | 지정 시 `result.json` 저장 |
