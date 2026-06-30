# CLAUDE.md

이 파일은 `mnist-numpy`와 `mnist-pytorch` 두 프로젝트를
동기화하며 작업할 때 따르는 공통 지침이다.
각 프로젝트의 구현 세부 규칙은 해당 프로젝트 폴더 안의 `CLAUDE.md`를 따른다.

## 1. 프로젝트 개요

두 프로젝트는 동일한 MNIST 문제를 서로 다른 프레임워크로 구현하는 비교 시리즈이다.

| 프로젝트 폴더 | 프레임워크 | conda 환경 |
|---|---|---|
| `mnist-numpy` | NumPy / CuPy | `numpy_py311`, `cupy_py311_cuda118` |
| `mnist-pytorch` | PyTorch | `torch_py311_cuda118` |

## 2. 동기화 원칙

두 프로젝트는 다음 항목을 항상 동일하게 유지한다.

- 폴더 구조 및 파일명 (numpy 전용 파일 제외)
- 모듈의 공개 인터페이스 (클래스명, 함수명, 인수명)
- `scripts/` CLI 사용법 (동일한 인수와 동작)
- `wrappers/` 인터페이스 (`fit`, `evaluate`, `predict` 시그니처)

## 3. 공통 파일 구조

두 프로젝트가 공유하는 폴더·파일 구조이다.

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

## 4. numpy 전용 파일

mnist-numpy 프로젝트에만 존재하는 파일이다. mnist-pytorch 프로젝트에는 해당 파일이 없다.

| 파일 | 이유 |
|---|---|
| `src/nn/functional.py` | autograd 없으므로 수동 구현 |
| `src/nn/modules.py` | autograd 없으므로 수동 구현 |
| `src/models/losses.py` | autograd 없으므로 수동 구현 |
| `src/models/optimizers.py` | `torch.optim` 없으므로 수동 구현 |

## 5. 작업 규칙

- 코드 작성 시 `README.md`에 정의된 스켈레톤과 시그니처를 반드시 적용한다. `README.md`를 SSOT로 삼는다.
- 공통 파일을 한쪽에 추가하면 반드시 다른 쪽에도 대응 파일을 추가한다.
- 공개 인터페이스(함수 시그니처, 클래스 API)를 변경하면 양쪽에 동시에 반영한다.
- `scripts/` CLI 인수와 동작이 달라지면 양쪽을 함께 수정한다.
- numpy 전용 파일(`src/nn/`, `src/models/losses.py`, `src/models/optimizers.py`)은 mnist-pytorch에 추가하지 않는다.

## 6. 문서 및 코드 작성 규칙

- 마크다운 문서와 코드 파일에 em dash, 유니코드 화살표(→, ← 등), 이모지를 사용하지 않는다.
- 키보드에서 직접 입력 가능한 ASCII 문자만 사용한다. 화살표는 -> 또는 => 를 사용한다.
- 단, 폴더 구조 트리에서는 ├, ─, │, └ 문자를 사용한다.
- 폴더 구조와 파일 리스트는 탐색기와 동일한 형태/순서를 유지한다: 폴더 알파벳순 -> 파일 알파벳순.

## 6.1. 노트북 작성 규칙

- Jupyter 노트북 셀의 `source` 배열에서 마지막 줄은 `\n`으로 끝내지 않는다.
- 즉, `source` 배열의 마지막 원소는 개행 문자 없이 끝나야 한다. (예: `"print(result)"`, not `"print(result)\n"`)
- 이를 지키지 않으면 에디터에서 각 셀 끝에 불필요한 빈 줄이 표시된다.

## 7. 레거시 참조 코드

두 프로젝트의 리모델링 기준이 되는 레거시 코드 경로이다.
`src/`, `scripts/`, `experiments/`, `notebooks/` 만 참조한다. `_core/` 폴더는 참조하지 않는다.

| 프레임워크 | 레거시 경로 |
|---|---|
| NumPy | `../99_deprecated/260621_mnist-numpy-from-scratch-ver1` |
| PyTorch | `../99_deprecated/260623_mnist-pytorch-from-scratch` |

## 8. Python 코딩 규칙

- 코드 내 한국어 삽입 금지. 식별자, 주석, 문자열 모두 영어로 작성한다.
- 세로 정렬(공백으로 맞추는 컬럼 정렬)을 사용하지 않는다.
- `pathlib.Path` 대신 `os.path` 를 사용한다.
- 타입 힌트를 사용하지 않는다.
- 파일 첫 줄에 `# src/data/filename.py: one-line description` 형식으로 프로젝트 루트 기준 경로를 포함하여 작성한다.
- 클래스와 최상위 함수에 1줄 docstring 을 작성한다. 클래스의 메서드에는 docstring 을 달지 않는다.
- 주석은 필요한 경우에만 최소한으로 삽입한다.
- 파일 헤더와 docstring 은 MNIST 특정 표현을 사용하지 않는다. 범용 표현으로 작성한다.
- 공통 네이밍을 가진 파일/클래스/함수는 양쪽 프로젝트에서 동일한 파일 헤더와 docstring 표현을 유지한다.
- `src/` 하위 모든 폴더에 빈 `__init__.py`를 둔다.
- `src/` 내부 파일 간 임포트는 `src.xxx` 절대 임포트를 사용한다. 상대 임포트(`..`, `.`)는 사용하지 않는다.
- `src/` 외부(`scripts/`, `experiments/` 등)에서는 `sys.path`로 프로젝트 루트를 추가한 뒤 `src.xxx`로 임포트한다.
