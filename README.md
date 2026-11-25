# 임상 대화 요약과 입력 단어 기여도 시각화

의사와 환자의 대화에서 진료기록의 **섹션과 요약문**을 함께 생성하고, 모델이 그 요약을 쓸 때 입력의 어느 단어에 영향을 받았는지 살펴본 연구입니다. MTS-Dialog 테스트 대화 200건에서 QLoRA로 학습한 Llama 3.2 3B는 섹션 149건을, 예시 세 개를 제공한 Gemini 2.5 Flash는 128건을 맞혔습니다.

**담당한 작업** · MTS-Dialog 학습 데이터 전처리, Llama QLoRA 학습, Gemini 3-shot 비교 실험, 정량 평가, Captum 기반 기여도 분석과 시각화를 직접 수행했습니다.

**논문** · 유영준, 이현민, 이세빈, 윤서연, 김웅식. 「경량 LLM을 이용한 임상 대화 요약 및 의료진 신뢰 확보를 위한 Gradient-based Attribution 시각화」. *HCI Korea 2026*, 1790–1795쪽. [논문 보기](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12746045)

## 요약 한 건을 따라가 보기

| | MTS-Dialog 첫 번째 테스트 사례 중 발췌 |
|---|---|
| 입력 대화 | “… demonstrated right contrast temporal mass …” |
| Llama가 생성한 요약 | “… demonstrated a right contrast temporal mass …” |

모델은 대화에 나온 표현을 요약에 다시 사용했습니다. 이 출력을 대상으로 입력 임베딩에 **Layer Integrated Gradients**를 적용한 결과, 입력의 `contrast`가 가장 큰 기여도(+9.0035)를 보였습니다. `glioma`는 두 토큰의 점수를 더하면 +5.4432였습니다.

![논문 표 2의 단어별 기여도. contrast가 9.0035, demonstrated가 8.4510, glioma가 5.4432로 상위 세 단어다.](assets/attribution.png)

그림은 논문 표 2의 점수를 다시 그린 것입니다. 단어 위치별로 서브워드의 부호 있는 점수를 합산하고 절댓값이 큰 순서로 정렬했습니다. `dialogue`처럼 지시문에 쓰인 단어도 순위에 나타납니다. 따라서 점수를 읽을 때는 원문 위치를 함께 확인해야 합니다. 의료진의 검토 시간이나 진단 정확도에 미치는 효과는 논문에서 후속 연구로 남겼습니다. [시각화 노트북 보기](notebooks/02_explain_summary.ipynb)

## 실험 결과

학습 1,201건, 검증 100건, 테스트 200건을 사용했습니다. 두 모델 모두 영어 대화에서 20개 섹션 중 하나를 고르고 `섹션 # 요약문` 형식으로 응답합니다. Llama에는 테스트 시 예시를 주지 않았고, Gemini에는 각 대화마다 학습 데이터에서 뽑은 예시 세 개를 제공했습니다.

| 논문 표 1 · 테스트 200건 | Llama 3.2 3B · QLoRA | Gemini 2.5 Flash · 3-shot |
|---|---:|---:|
| 섹션 분류 정확도 | **74.5%** (149/200) | 64.0% (128/200) |
| ROUGE-1 | **0.4072** | 0.3782 |
| ROUGE-2 | 0.1769 | **0.1840** |
| ROUGE-L | **0.3467** | 0.3155 |
| BERTScore F1 | **0.8994** | 0.8924 |
| BLEURT-20 | 0.5432 | **0.5497** |
| 종합 점수 | **0.6166** | 0.6068 |

종합 점수는 ROUGE-1, BERTScore F1, BLEURT-20의 산술평균입니다. 표에는 논문에 보고한 수치를 실었습니다. 섹션 분류 정확도는 보관 중인 두 모델의 예측 CSV로 다시 확인했습니다.

## 코드

| 파일 | 하는 일 |
|---|---|
| [01_train_llama_qlora.ipynb](notebooks/01_train_llama_qlora.ipynb) | 대화를 학습 프롬프트로 변환하고 4비트 NF4, LoRA rank 8로 10에포크 학습합니다. 검증 손실이 가장 낮은 어댑터를 저장합니다. |
| [02_explain_summary.ipynb](notebooks/02_explain_summary.ipynb) | 어댑터로 한 건을 요약하고, 생성된 토큰과 입력 토큰 사이의 기여도를 계산합니다. 각 단어가 지시문과 대화 본문 중 어디에서 왔는지 확인할 수 있습니다. |
| [gemini_baseline.py](scripts/gemini_baseline.py) | 3-shot 프롬프트를 구성합니다. 로컬 미리보기와 Gemini API를 통한 예측 저장을 지원합니다. |
| [score_predictions.py](scripts/score_predictions.py) | `output,ground_truth` 두 열이 있는 CSV를 읽어 섹션 정확도를 계산합니다. 전체 평가 모드에서는 요약 지표도 계산합니다. |

## 로컬 실행

**데이터.** 저장소 루트에 `data/` 폴더를 만들고 아래 세 파일을 넣습니다. 위 사례의 대화는 Asma Ben Abacha, Wen-wai Yim, Yadan Fan, Thomas Lin의 MTS-Dialog에서 일부 발췌했습니다. [공식 데이터 파일](https://github.com/abachaa/MTS-Dialog/tree/main/Main-Dataset) · [데이터셋 논문](https://aclanthology.org/2023.eacl-main.168/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

```text
data/
  MTS-Dialog-TrainingSet.csv
  MTS-Dialog-ValidationSet.csv
  MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv
```

**Llama 학습과 분석.** Python 3.10 환경에서 bfloat16을 지원하는 NVIDIA GPU용 PyTorch를 설치하고, 기본 모델 접근 권한이 있는 Hugging Face 계정으로 인증합니다. 아래 명령을 저장소 루트에서 실행하고 노트북을 01 → 02 순서로 엽니다. 01이 생성한 어댑터는 `artifacts/llama-3.2-3b-mts-qlora/`에 저장됩니다. 제공한 패키지 구성은 공개용 코드의 실행 환경이며, 재학습 시에는 논문의 예측과 점수가 달라질 수 있습니다. [기본 모델과 이용 조건](https://huggingface.co/meta-llama/Llama-3.2-3B)

```bash
python -m pip install -r requirements.txt
huggingface-cli login
python -m jupyterlab
```

02의 기본 실행은 대화 한 건을 설명합니다. 마지막 셀에서 `EXPORT_FULL_TEST = True`로 설정하면 전체 테스트셋의 요약을 `artifacts/llama_predictions.csv`에 저장합니다.

**Gemini 비교.** 다음 명령은 첫 번째 테스트 대화의 프롬프트를 로컬에서 출력합니다. 공개용 스크립트의 기본 시드는 42입니다. 논문 실험은 시드를 고정하지 않아 당시 선택된 예시와 차이가 생길 수 있습니다.

```bash
python scripts/gemini_baseline.py
```

실제 예측을 생성하려면 환경변수 `GEMINI_API_KEY`를 설정하고 다음 명령을 실행합니다. `--generate`는 선택한 테스트 대화와 학습 예시 세 개를 Google API에 전송합니다. `--limit`은 테스트 건수를 정합니다. 기본 모델 ID는 연구 당시 사용한 `gemini-2.5-flash`이며, 다른 모델로 비교하려면 `--model`로 지정합니다.

```bash
python -m pip install google-genai
python scripts/gemini_baseline.py --generate --limit 1
python scripts/score_predictions.py artifacts/gemini.csv
```

**평가.** 섹션 정확도 계산에는 Python 표준 라이브러리만 필요합니다. 전체 요약 지표를 계산하려면 별도 Python 3.10 환경에서 다음 명령을 실행합니다. 처음 실행할 때 평가 모델을 내려받습니다.

```bash
python -m pip install -r requirements-eval.txt
python scripts/score_predictions.py artifacts/llama_predictions.csv --full
```
