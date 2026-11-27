# 임상 대화 요약과 입력 단어 기여도 분석

의사와 환자의 영어 대화에서 진료기록의 20개 섹션 중 하나를 선택하고, 해당 섹션에 들어갈 요약문을 생성했습니다. MTS-Dialog 전처리, Llama 3.2 3B의 4비트 QLoRA 미세조정, Gemini 비교 실험과 입력 단어 기여도 분석을 담당했습니다.

## 모델 비교

학습 1,201건, 검증 100건, 테스트 200건을 사용했습니다. Llama는 추가 예시 없이 답했고, Gemini에는 테스트 대화마다 학습 예시 세 개를 제공했습니다.

| 테스트 200건 | Llama 3.2 3B · QLoRA | Gemini 2.5 Flash · 3-shot |
| --- | ---: | ---: |
| 섹션 정확도 | **74.5%** (149/200) | 64.0% (128/200) |
| ROUGE-1 | **0.4072** | 0.3782 |
| ROUGE-2 | 0.1769 | **0.1840** |
| ROUGE-L | **0.3467** | 0.3155 |
| BERTScore F1 | **0.8994** | 0.8924 |
| BLEURT-20 | 0.5432 | **0.5497** |
| 종합 점수 | **0.6166** | 0.6068 |

Llama는 Gemini보다 섹션을 21건 더 맞혔습니다. 요약문에서는 Llama의 ROUGE-L과 BERTScore가 높았고, Gemini의 ROUGE-2와 BLEURT-20이 높았습니다. 종합 점수는 논문 표 1에서 사용한 ROUGE-1, BERTScore F1, BLEURT-20의 산술평균입니다.

## 임상 대화 한 건의 요약 결과와 입력 단어 기여도

MTS-Dialog 테스트 대화에서 의사가 MRI 소견을 설명한 부분입니다. 모델은 이 사례의 섹션을 정답과 같은 `GENHX`로 예측했습니다.

| 비교 대상 | MRI 소견에 해당하는 구절 |
| --- | --- |
| 입력 대화 | “… demonstrated right contrast temporal mass …” |
| Llama가 생성한 요약 | “… demonstrated a right contrast temporal mass …” |
| 데이터셋의 참조 요약 | “… demonstrated right contrast-enhancing temporal mass …” |

생성문은 대화의 표현을 거의 그대로 사용했고, 참조 요약은 같은 부분을 *contrast-enhancing*으로 기록했습니다. 이 요약을 생성할 때 어떤 입력 단어가 기여했는지 Captum의 Layer Integrated Gradients로 분석했습니다.

![논문 표 2의 입력 단어별 기여도 상위 10개. contrast, demonstrated, glioma 순입니다.](assets/attribution.png)

같은 단어 위치에 속한 토큰의 점수를 부호 그대로 더한 결과, `contrast`(+9.0035), `demonstrated`(+8.4510), `glioma`(+5.4432) 순으로 높았습니다. 그림은 이 대화 한 건의 결과이며, 지시문에 들어간 `dialogue`도 상위 10개에 포함됩니다. [기여도 계산 노트북](notebooks/02_explain_summary.ipynb)

## 실행 방법

1. Python 3.10과 bfloat16 연산을 지원하는 CUDA GPU를 준비합니다. [MTS-Dialog 공식 배포본](https://github.com/abachaa/MTS-Dialog/tree/main/Main-Dataset)의 `MTS-Dialog-TrainingSet.csv`, `MTS-Dialog-ValidationSet.csv`, `MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv`를 `data/`에 둡니다.
2. GPU에 맞는 PyTorch 설치 후 `python -m pip install -r requirements.txt`를 실행하고, [기본 모델](https://huggingface.co/meta-llama/Llama-3.2-3B)에 접근할 수 있는 Hugging Face 계정으로 로그인합니다.
3. [학습 노트북](notebooks/01_train_llama_qlora.ipynb)에서 4비트 NF4 · LoRA rank 8로 10에포크 학습한 뒤 [기여도 분석 노트북](notebooks/02_explain_summary.ipynb)을 실행합니다. 전체 테스트 예측은 분석 노트북의 `EXPORT_FULL_TEST`로 저장합니다.

| 작업 | 저장소 루트에서 실행할 명령 |
| --- | --- |
| Gemini 프롬프트 한 건 확인 | `python scripts/gemini_baseline.py` |
| Gemini로 테스트 200건 예측 | `python scripts/gemini_baseline.py --generate --limit 200` |
| 예측 CSV의 섹션 정확도 계산 | `python scripts/score_predictions.py artifacts/gemini.csv` |
| Llama 요약 지표까지 평가 | `python scripts/score_predictions.py artifacts/llama_predictions.csv --full` |

Gemini 추론에는 `google-genai`와 환경변수 `GEMINI_API_KEY`가 필요합니다. `--generate`를 지정하면 선택한 대화와 예시가 Google API로 전송됩니다. 기본 시드는 42이며, 논문 실험에서는 예시 추출 시드를 고정하지 않았습니다. 전체 지표 평가는 별도 Python 3.10 환경에 `requirements-eval.txt`를 설치해 실행합니다.

**논문** · 유영준 외, 「경량 LLM을 이용한 임상 대화 요약 및 의료진 신뢰 확보를 위한 Gradient-based Attribution 시각화」, HCI Korea 2026. [논문 보기](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12746045)

**데이터** · 대화 예시는 Asma Ben Abacha 외의 MTS-Dialog에서 발췌했습니다. [데이터셋 논문](https://aclanthology.org/2023.eacl-main.168/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
