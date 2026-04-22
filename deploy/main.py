import os
import numpy as np
import joblib
import torch
import torch.nn as nn
import lightgbm as lgb
from fastapi import FastAPI
from pydantic import BaseModel

# ── Model definition (must match training code) ──────────────────────────────
class TabularMLP(nn.Module):
    def __init__(self, cardinalities, n_num_features, hidden_dims, dropout=0.3):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(n_cats + 1, min(50, (n_cats + 1) // 2))
            for n_cats in cardinalities
        ])
        emb_dim = sum(min(50, (n + 1) // 2) for n in cardinalities)
        in_dim = emb_dim + n_num_features
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, cats, nums):
        embs = [emb(cats[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [nums], dim=1)
        return self.mlp(x).squeeze(1)


# ── Load artifacts at startup ─────────────────────────────────────────────────
# Works both locally (models one level up) and in Docker (models copied alongside app)
_script_dir = os.path.dirname(os.path.abspath(__file__))
_docker_models = os.path.join(_script_dir, 'models')
_local_models  = os.path.join(_script_dir, '..', 'models')
MODELS_DIR = _docker_models if os.path.exists(_docker_models) else _local_models

feature_info    = joblib.load(os.path.join(MODELS_DIR, 'feature_info.joblib'))
label_encoders  = joblib.load(os.path.join(MODELS_DIR, 'label_encoders.joblib'))
scaler          = joblib.load(os.path.join(MODELS_DIR, 'scaler.joblib'))
mlp_config      = joblib.load(os.path.join(MODELS_DIR, 'mlp_config.joblib'))

cat_cols = feature_info['cat_cols']
num_cols = feature_info['num_cols']

# Load MLP
device = torch.device('cpu')
mlp_model = TabularMLP(
    mlp_config['cardinalities'],
    mlp_config['n_num_features'],
    mlp_config['hidden_dims'],
    mlp_config['dropout'],
)
mlp_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'mlp_state_dict.pt'), map_location=device))
mlp_model.eval()

# Load LightGBM
lgbm_model = lgb.Booster(model_file=os.path.join(MODELS_DIR, 'lgbm_model.txt'))


# ── Request schema ────────────────────────────────────────────────────────────
class InputFeatures(BaseModel):
    age: float
    workclass: str
    education_num: float
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: float
    capital_loss: float
    hours_per_week: float
    native_country: str


# ── Shared preprocessing ──────────────────────────────────────────────────────
def preprocess(data: InputFeatures):
    # Map request fields to dataset column names
    raw = {
        'workclass':      data.workclass,
        'marital-status': data.marital_status,
        'occupation':     data.occupation,
        'relationship':   data.relationship,
        'race':           data.race,
        'sex':            data.sex,
        'native-country': data.native_country,
    }
    num_raw = {
        'age':            data.age,
        'education-num':  data.education_num,
        'capital-gain':   data.capital_gain,
        'capital-loss':   data.capital_loss,
        'hours-per-week': data.hours_per_week,
    }

    # Label encode categoricals
    cat_encoded = []
    for col in cat_cols:
        le = label_encoders[col]
        val = raw[col]
        encoded = le.transform([val])[0] if val in set(le.classes_) else 0
        cat_encoded.append(encoded)

    # Scale numericals
    num_array = np.array([[num_raw[c] for c in num_cols]], dtype='float32')
    num_scaled = scaler.transform(num_array).astype('float32')

    return np.array(cat_encoded, dtype='int64'), num_scaled


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title='Adult Income Predictor')


@app.get('/')
def root():
    return {'message': 'Adult Income Predictor API. Use POST /predict/mlp or POST /predict/tree'}


@app.post('/predict/mlp')
def predict_mlp(data: InputFeatures):
    cat_arr, num_arr = preprocess(data)
    cats = torch.tensor(cat_arr, dtype=torch.long).unsqueeze(0)
    nums = torch.tensor(num_arr, dtype=torch.float32)
    with torch.no_grad():
        logit = mlp_model(cats, nums)
        prob  = torch.sigmoid(logit).item()
    prediction = '>50K' if prob >= 0.5 else '<=50K'
    return {'prediction': prediction, 'probability': round(prob, 4)}


@app.post('/predict/tree')
def predict_tree(data: InputFeatures):
    cat_arr, num_arr = preprocess(data)
    features = np.hstack([cat_arr, num_arr[0]]).reshape(1, -1)
    prob = float(lgbm_model.predict(features)[0])
    prediction = '>50K' if prob >= 0.5 else '<=50K'
    return {'prediction': prediction, 'probability': round(prob, 4)}
