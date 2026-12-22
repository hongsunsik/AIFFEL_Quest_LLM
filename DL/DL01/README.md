# AIFFEL Campus Online Code Peer Review Templete
- 코더 : 홍선식
- 리뷰어 : 정민경


# PRT(Peer Review Template)
- [ ]  **1. 주어진 문제를 해결하는 완성된 코드가 제출되었나요?**
    - 문제에서 요구하는 최종 결과물이 첨부되었는지 확인

    - 프로젝트1 MSE : 2880
<img width="599" height="137" alt="Pasted Graphic 1" src="https://github.com/user-attachments/assets/0f78c848-b550-4033-bdf0-4541841bf34c" />
     
    - 프로젝트2 RMSE : 141
<img width="421" height="353" alt="Pasted Graphic" src="https://github.com/user-attachments/assets/5c5a9355-7240-4d6e-91c6-5b92d9f5bc6a" />

    
- [ ]  **2. 전체 코드에서 가장 핵심적이거나 가장 복잡하고 이해하기 어려운 부분에 작성된 
주석 또는 doc string을 보고 해당 코드가 잘 이해되었나요?**

```python
def train(lr, epochs=10000):
    W = np.random.RandomState(42).rand(10)
    b = 0.5
    for i in range(epochs):
        dW, db = gradient(X_train, W, b, y_train)
        W -= lr * dW
        b -= lr * db
    return W, b
 ```   
    - 해당 코드 블럭을 왜 핵심적이라고 생각하는지 확인
    - 해당 코드 블럭에 doc string/annotation이 달려 있는지 확인
    - 해당 코드의 기능, 존재 이유, 작동 원리 등을 기술했는지 확인
    - 주석을 보고 코드 이해가 잘 되었는지 확인
        - 중요! 잘 작성되었다고 생각되는 부분을 캡쳐해 근거로 첨부
        
- [ ]  **3. 에러가 난 부분을 디버깅하여 문제를 해결한 기록을 남겼거나
새로운 시도 또는 추가 실험을 수행해봤나요?**


    0.001 5376.871464649377
    0.01 3443.2371428345873
    0.1 2898.0087528855925
    0.1이 제일 잘 내려가서 이걸로 정했다.


    - 문제 원인 및 해결 과정을 잘 기록하였는지 확인
    - 프로젝트 평가 기준에 더해 추가적으로 수행한 나만의 시도, 
    실험이 기록되어 있는지 확인
        - 중요! 잘 작성되었다고 생각되는 부분을 캡쳐해 근거로 첨부
        
- [ ]  **4. 회고를 잘 작성했나요?**
    - 주어진 문제를 해결하는 완성된 코드 내지 프로젝트 결과물에 대해
    배운점과 아쉬운점, 느낀점 등이 기록되어 있는지 확인
    - 전체 코드 실행 플로우를 그래프로 그려서 이해를 돕고 있는지 확인
        - 중요! 잘 작성되었다고 생각되는 부분을 캡쳐해 근거로 첨부
     
       <img width="301" height="847" alt="image" src="https://github.com/user-attachments/assets/b27aa99f-01e6-4fba-8299-6e2f60b96ce6" /
         본인이 헷갈려 하는 용어들을 하나씩 나열하고 배운점으로 기록되어 있다고 생각합니다!!
- [ ]  **5. 코드가 간결하고 효율적인가요?**
      <img width="664" height="302" alt="image" src="https://github.com/user-attachments/assets/2922f680-da58-4e60-94a7-7724da44bf29" />
        코드 중복을 최소화하고 범용적으로 부분이 잘 작성되었다고 생각이 돼서 근거 첨부합니다.

# 회고(참고 링크 및 코드 개선)
```
1. 돌아가는 코드에서 '설명 가능한 파이프라인'으로 구조화
처음에는 노트북 셀 흐름대로 위에서 아래로 쭉 나열했지만, load_data · add_datetime_features · evaluate_predictions로 역할을 쪼개고 보니 어디서 어떤 값이 바뀌는지 한눈에 들어왔다. 모델링 코드도 결국 유지보수하는 코드니까, 상수(FEATURES, TARGET)를 빼고 함수 단위로 책임을 나누는 습관을 유지해야겠다.

2. 숫자(RMSE) 하나만 보지 않고 모델의 한계까지 확인
단순히 RMSE를 찍고 끝내는 대신, R²와 음수 예측 비율(negative_pred_ratio)을 같이 출력하게 바꿨다. 선형 회귀가 대여량(count)을 음수로 예측하는 걸 수치로 직접 확인하니, 다음 실험에서 log1p 변환이나 트리 계열 모델을 왜 써야 하는지 근거가 훨씬 명확해졌다.

3. 데이터 성격에 맞는 검증 방식 고민 (다음 액션)
지금은 train_test_split으로 랜덤하게 섞어서 나눴지만, 시간 흐름이 있는 데이터라 미래 정보가 과거 예측에 섞일 여지가 있다. 다음에는 시간순 분할로 기준을 바꾸고, 스케일링 없이 coef_를 비교했던 부분까지 같이 다듬어볼 생각이다.

from pathlib import Path
import gdown
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_URL = "https://drive.google.com/uc?id=1KSQVnefQtRarL-6w5vdd4368hebk3IYG"
DATA_PATH = Path("train.csv")
FEATURES = [
    "season", "holiday", "workingday", "weather", "temp", "atemp",
    "humidity", "windspeed", "year", "month", "day", "hour",
]
TARGET = "count"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        gdown.download(DATA_URL, str(DATA_PATH), quiet=False)
    df = pd.read_csv(DATA_PATH)
    dt = pd.to_datetime(df["datetime"])
    return df.assign(
        year=dt.dt.year, month=dt.dt.month, day=dt.dt.day, hour=dt.dt.hour
    )


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    clipped = np.clip(y_pred, 0, None)
    return {
        "rmse_raw": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "rmse_clipped": float(np.sqrt(mean_squared_error(y_true, clipped))),
        "r2": float(r2_score(y_true, y_pred)),
        "neg_ratio": float((y_pred < 0).mean()),
    }


df = load_data()
X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df[TARGET], test_size=0.2, random_state=42
)

model = LinearRegression().fit(X_train, y_train)
preds = model.predict(X_test)

print(pd.Series(evaluate(y_test, preds)).round(4))
print(pd.Series(model.coef_, index=FEATURES).sort_values().round(4))

```
