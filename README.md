# 기울기 누적으로 32장 배치 학습 재현하기

load_digits 손글씨 숫자 데이터로 다음 세 방법을 비교합니다.

- A: 32장 평균 손실로 1번 갱신 (기준)
- B: 8장마다 바로 갱신
- C: 8장씩 4묶음 기울기 누적(손실/4) 후 1번 갱신

추가로 4장 조건(8묶음 누적, 손실/8)에서 처음 32장만 실행합니다.

## 필요한 패키지
- Python 3.9 이상
- torch
- scikit-learn
- numpy

```
pip install torch scikit-learn numpy
```

## 실행 방법
```
python grad_accum.py
```
CPU만으로 실행됩니다. 실행하면 (1) 첫 32장 후 A와의 최대 가중치 차이, (2) 5에포크 후 갱신 횟수·정답 수·정확도 표, (3) 4장 조건 결과가 출력됩니다.

## 설정
- 데이터 분할: train_size=1280, stratify=y, random_state=42 (테스트 517장)
- 모델: Linear(64, 32) -> ReLU -> Linear(32, 10)
- 손실/최적화: CrossEntropyLoss(평균), SGD(lr=0.1, momentum=0), 5에포크
- 초기 가중치를 저장해 A·B·C·4장 실험이 모두 같은 상태에서 시작, 샘플 순서 고정(셔플 없음)
