# SpinalNet Project

**ResNet-18, VGG-19, ViT-B/16에서 기본 분류층과 SpinalNet 분류층을 비교하는 이미지 분류 실험.** 터미널 학습 코드 기준으로 백본과 분류층을 무작위 초기화하고, 검증 정확도로 체크포인트 선택.

![SpinalNet Project 처리 흐름](docs/architecture.svg)

## 연구 개요

- **목적** — CIFAR-100과 연기 이미지 분류에서 기본 분류층과 SpinalNet 분류층의 성능을 비교.
- **필요성** — 백본과 분류층을 동시에 바꾸면 어떤 변경이 성능 차이에 기여했는지 판단하기 어려움. 같은 백본에서 분류층을 바꿔 비교할 수 있는 실험 구성.
- **핵심** — ResNet-18, VGG-19, ViT-B/16에 두 분류층을 연결. SpinalNet은 입력 특징을 둘로 나눠 이전 단계의 출력과 번갈아 결합하며, 검증 정확도로 체크포인트 선정.

### 기술 스택과 구현

- **언어** — Python
- **프레임워크·도구** — PyTorch, torchvision, NumPy, Jupyter Notebook
- **핵심 구현** — SpinalNet 분류층 구현, ResNet-18·VGG-19·ViT-B/16 분류층 비교, 검증 정확도 기반 체크포인트 선택

## 데이터 공개 범위

- 연기 이미지 — 프로젝트 데이터셋 비공개.
- CIFAR-100 — 공개 데이터셋. `--download` 옵션으로 별도 다운로드.
- 합성 모드 — 다운로드 없이 생성된 이미지로 학습·평가 경로 확인.

## 데이터 없이 학습·평가 확인

권장 환경 — Python 3.10 또는 3.11.

```sh
python -m pip install -r requirements.txt
python run.py train --dataset synthetic --epochs 1 --limit 8 --checkpoint outputs/demo.pt
python run.py evaluate --dataset synthetic --limit 8 --checkpoint outputs/demo.pt
```

합성 모드의 정확도는 동작 확인용.

![실행 시 생성되는 합성 이미지 예시](docs/synthetic-sample.png)

## CIFAR-100과 자체 이미지

```sh
python run.py train --dataset cifar100 --download --backbone resnet18 --head spinal --checkpoint outputs/cifar100.pt --results outputs/cifar100.json
python run.py evaluate --dataset cifar100 --checkpoint outputs/cifar100.pt
```

- CIFAR-100 경로 — `--data /path/to/cifar100`. 학습 45,000장, 검증 5,000장, 공식 테스트 10,000장.
- 비교 설정 — `--head original`로 백본의 기본 분류층 사용. `--protocol notebook`으로 원본 노트북의 분할 순서·전처리·학습률 적용.
- 자체 이미지 — `--dataset smoke --data /path/to/images`. 하위 구조는 `train/<class>/`, `valid/<class>/`, `test/<class>/`.

## 실험 노트북

[`src/`](src/)의 노트북 12개 — CIFAR-100 및 연기 이미지 실험, SpinalNet과 기본 분류층 비교, 기존 텍스트 셀 출력. 실행 전 로컬 데이터 경로 설정 필요.

## 저장된 실험 결과

[`outputs/`](outputs/)의 CIFAR-100 ResNet-18 + SpinalNet 실행 3건. 각 실행에 `results.json`, `train.log`, `best.pt` 포함.

| 실행 | 테스트 정확도 |
| --- | ---: |
| [기본 프로토콜 · CPU](outputs/cifar100_resnet18_spinal/results.json) | 10.60% |
| [기본 프로토콜 · GPU](outputs/cifar100_resnet18_spinal_gpu/results.json) | 10.47% |
| [노트북 프로토콜](outputs/cifar100_notebook_resnet18_spinal/results.json) | 30.54% |

저장된 체크포인트 평가. `--data`에 로컬 CIFAR-100 경로 지정.

```sh
python run.py evaluate --dataset cifar100 --data /path/to/cifar100 --checkpoint outputs/cifar100_notebook_resnet18_spinal/best.pt
```
