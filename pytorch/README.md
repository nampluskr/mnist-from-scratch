---
tags: [project, pytorch, cuda, DEV]
created: 2026-06-26
updated: 2026-06-26
---

# MNIST PyTorch From Scratch

이 프로젝트는 NumPy 기준 구현을 바탕으로 MNIST 분류기를 PyTorch로 재구현하는 시리즈의 두 번째 단계이다.
NumPy/CuPy → **PyTorch** → TensorFlow → JAX 순서로 이어지는 framework 비교 시리즈에 속한다.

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
├── models/
│   ├── mlp.py
│   ├── cnn.py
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

이 프로젝트에서 사용하는 conda 환경은 다음 한 개이다.

| 환경명 | Python | CUDA | 용도 |
|---|---:|---:|---|
| `torch_py311_cuda118` | 3.11 | 11.8 | CUDA 11.8 기반 PyTorch |

conda와 pip 방식 중 하나를 선택해서 설치한다. 같은 환경에서 conda PyTorch와 pip PyTorch를 섞어 설치하지 않는다.

## 4. torch_py311_cuda118 환경 생성 및 설치

### 4.1. 환경 생성

```bash
conda create -n torch_py311_cuda118 python=3.11
conda activate torch_py311_cuda118
```

### 4.2. 공통 라이브러리 설치

```bash
pip install numpy pytest matplotlib jupyterlab ipykernel
```

### 4.3. PyTorch CUDA 11.8 설치

conda 방식 (권장):

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

pip 방식 (대안):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 4.4. mkl 버전 충돌 해결

conda 방식으로 PyTorch를 설치하면 `mkl=2025.x`가 함께 설치된다.
PyTorch 2.5.x는 `mkl=2025.x`와 충돌하여 다음 오류를 발생시킬 수 있다.

```
ImportError: libtorch_cpu.so: undefined symbol: iJIT_NotifyEvent
```

이 오류가 발생하면 mkl을 2024 계열로 다운그레이드한다.

```bash
conda install mkl=2024.2.2 -c conda-forge --freeze-installed
```

`--freeze-installed` 옵션은 mkl만 교체하고 pytorch 등 나머지 패키지를 변경하지 않도록 한다.

### 4.5. Jupyter kernel 등록

```bash
python -m ipykernel install --user --name torch_py311_cuda118 --display-name "Python (torch_py311_cuda118)"
```

### 4.6. 설치 확인

```bash
python --version
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

실제 확인된 출력은 다음과 같다.

| 항목 | 확인값 |
|---|---|
| Python version | `3.11.15` |
| `torch.__version__` | `2.5.1.post303` |
| `torch.version.cuda` | `11.8` |
| `torch.cuda.is_available()` | `True` |

## 5. 설치 후 검증 기록 항목

환경을 만든 뒤에는 다음 항목을 실험 로그에 기록한다.

| 기록 항목 | 확인 방법 | 해당 환경 |
|---|---|---|
| Python version | `python --version` | 전체 |
| PyTorch version | `torch.__version__` | 전체 |
| CUDA runtime version | `torch.version.cuda` | 전체 |
| GPU 인식 여부 | `torch.cuda.is_available()` | 전체 |
| conda 환경명 | 실험 결과에 반드시 병기 | 전체 |

검증 결과는 실험 로그 또는 환경 기록 문서에 보관한다.

## 6. 참고

관련 공식 문서는 다음과 같다. 실제 설치 직전 최신 내용을 다시 확인한다.

| 항목 | 출처 |
|---|---|
| PyTorch previous versions | https://pytorch.org/get-started/previous-versions/ |
| PyTorch install guide | https://pytorch.org/get-started/locally/ |

## 7. scripts 사용법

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
| `--checkpoint` | 자동 생성 | 모델 가중치 경로. 미지정 시 `outputs/{task}/{exp}/model.pth` |
| `--output_dir` | checkpoint 폴더 | 결과 저장 디렉터리 |
| `--save` | `False` | 지정 시 `result.json` 저장 |
