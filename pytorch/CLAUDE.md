# CLAUDE.md

이 파일은 `260626_mnist-pytorch-from-scratch` 프로젝트에서 작업할 때 따르는 지침이다.

## 1. 프로젝트 목적

PyTorch로 MNIST 분류기를 구현한다.
`nn.Module`, autograd, `torch.optim`을 사용하여 딥러닝 프레임워크의 표준적인 구현 방식을 따른다.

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

- `src/core/optimizers.py`는 존재하지 않는다.
- 옵티마이저는 `torch.optim.SGD`, `torch.optim.Adam` 등을 사용한다.
- `src/core/factory.py`에서 옵티마이저 인스턴스를 생성한다.

### 학습 루프 규칙

- 역전파는 `loss.backward()` + `optimizer.step()` 패턴을 사용한다.
- `optimizer.zero_grad()`를 매 스텝 전에 호출한다.

### 저장 포맷

- 모델 파라미터: `.pt`
- `src/utils/checkpoint.py`의 `save_checkpoint`, `load_checkpoint`를 통해서만 저장·로드한다.

### 문서 및 코드 작성 규칙

- 마크다운 문서와 코드 파일에 em dash, 유니코드 화살표(→, ← 등), 이모지를 사용하지 않는다.
- 키보드에서 직접 입력 가능한 ASCII 문자만 사용한다. 화살표는 -> 또는 => 를 사용한다.

### Python 코딩 규칙

- 코드 내 한국어 삽입 금지. 식별자, 주석, 문자열 모두 영어로 작성한다.
- 세로 정렬(공백으로 맞추는 컬럼 정렬)을 사용하지 않는다.
- `pathlib.Path` 대신 `os.path` 를 사용한다.
- 타입 힌트를 사용하지 않는다.
- 파일 첫 줄에 `# src/data/filename.py: one-line description` 형식으로 프로젝트 루트 기준 경로를 포함하여 작성한다.
- 클래스와 최상위 함수에 1줄 docstring 을 작성한다. 클래스의 메서드에는 docstring 을 달지 않는다.
- 주석은 필요한 경우에만 최소한으로 삽입한다.
- `src/` 하위 모든 폴더에 빈 `__init__.py`를 둔다.
- `src/` 내부 파일 간 임포트는 `src.xxx` 절대 임포트를 사용한다. 상대 임포트(`..`, `.`)는 사용하지 않는다.
- `src/` 외부(`scripts/`, `experiments/` 등)에서는 `sys.path`로 프로젝트 루트를 추가한 뒤 `src.xxx`로 임포트한다.
