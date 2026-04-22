# Adult Income Predictor — Deployment

Two models served via FastAPI:
- `POST /predict/mlp` — PyTorch MLP with categorical embeddings
- `POST /predict/tree` — LightGBM gradient boosting model

## Run with Docker

```bash
cd assignments/assignment_2
docker-compose up
```

API will be available at http://localhost:8000

## Example Request

```bash
curl -X POST http://localhost:8000/predict/mlp \
  -H "Content-Type: application/json" \
  -d '{
    "age": 39,
    "workclass": "State-gov",
    "education_num": 13,
    "marital_status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital_gain": 2174,
    "capital_loss": 0,
    "hours_per_week": 40,
    "native_country": "United-States"
  }'
```

## Example Response

```json
{"prediction": "<=50K", "probability": 0.3241}
```

## Input Fields

| Field | Type | Example |
|---|---|---|
| age | float | 39 |
| workclass | string | "Private", "Self-emp-not-inc", "State-gov", "Federal-gov", "Local-gov", "Self-emp-inc", "Without-pay" |
| education_num | float | 13 (= Bachelors) |
| marital_status | string | "Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed" |
| occupation | string | "Tech-support", "Craft-repair", "Exec-managerial", "Prof-specialty", "Adm-clerical" |
| relationship | string | "Wife", "Own-child", "Husband", "Not-in-family", "Other-relative", "Unmarried" |
| race | string | "White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other" |
| sex | string | "Male", "Female" |
| capital_gain | float | 0 |
| capital_loss | float | 0 |
| hours_per_week | float | 40 |
| native_country | string | "United-States", "Mexico", "Philippines" |

## Run without Docker

```bash
cd assignments/assignment_2/deploy
pip install -r requirements.txt
uvicorn main:app --reload
```
