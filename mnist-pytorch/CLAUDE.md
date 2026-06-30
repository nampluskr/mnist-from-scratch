# CLAUDE.md

이 파일은 `mnist-pytorch` 프로젝트에서 작업할 때 따르는 지침이다.

## 1. 프로젝트 목적

PyTorch로 MNIST 분류기를 구현한다.
`nn.Module`, autograd, `torch.optim`을 사용하여 딥러닝 프레임워크의 표준적인 구현 방식을 따른다.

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
│   ├── metrics.py
│   └── mlp.py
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
| MLP / CNN | `torch_py311_cuda118` | `conda run -n torch_py311_cuda118 python scripts/train.py` |

## 4. 구현 규칙

### 모델 구현 규칙

- 모든 모델은 `torch.nn.Module`을 상속한다.
- `src/nn/` 폴더는 존재하지 않는다. activations, layers, losses는 `torch.nn` 또는 `torch.nn.functional`을 직접 사용한다.
- 수동 backward 구현을 작성하지 않는다. autograd가 처리한다.

### 옵티마이저 규칙

- 옵티마이저는 `torch.optim.SGD`, `torch.optim.Adam` 등 `torch.optim`을 사용한다.
- 옵티마이저 인스턴스는 `src/core/factory.py`에서 생성한다.

### 학습 루프 규칙

- 역전파는 `loss.backward()` + `optimizer.step()` 패턴을 사용한다.
- `optimizer.zero_grad()`를 매 스텝 전에 호출한다.

### 저장 포맷

- 모델 파라미터: `.pth`
- `src/utils/io.py`의 `save_model`, `load_model`을 통해서만 저장·로드한다.

