import os
import numpy as np
import joblib
import torch
import torch.nn as nn
import lightgbm as lgb
import streamlit as st

# ── Model definition (must match training) ───────────────────────────────────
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


# ── Load models (cached so they only load once) ───────────────────────────────
@st.cache_resource
def load_models():
    d = 'models'
    feature_info   = joblib.load(os.path.join(d, 'feature_info.joblib'))
    label_encoders = joblib.load(os.path.join(d, 'label_encoders.joblib'))
    scaler         = joblib.load(os.path.join(d, 'scaler.joblib'))
    mlp_config     = joblib.load(os.path.join(d, 'mlp_config.joblib'))

    mlp = TabularMLP(
        mlp_config['cardinalities'],
        mlp_config['n_num_features'],
        mlp_config['hidden_dims'],
        mlp_config['dropout'],
    )
    mlp.load_state_dict(torch.load(os.path.join(d, 'mlp_state_dict.pt'), map_location='cpu'))
    mlp.eval()

    lgbm = lgb.Booster(model_file=os.path.join(d, 'lgbm_model.txt'))

    return mlp, lgbm, feature_info['cat_cols'], feature_info['num_cols'], label_encoders, scaler


def preprocess(raw_cat, raw_num, cat_cols, num_cols, label_encoders, scaler):
    cat_encoded = []
    for col in cat_cols:
        le  = label_encoders[col]
        val = raw_cat[col]
        cat_encoded.append(le.transform([val])[0] if val in set(le.classes_) else 0)

    num_array  = np.array([[raw_num[c] for c in num_cols]], dtype='float32')
    num_scaled = scaler.transform(num_array).astype('float32')
    return np.array(cat_encoded, dtype='int64'), num_scaled


def predict(mlp, lgbm, cat_arr, num_arr):
    # MLP
    cats  = torch.tensor(cat_arr, dtype=torch.long).unsqueeze(0)
    nums  = torch.tensor(num_arr, dtype=torch.float32)
    with torch.no_grad():
        mlp_prob = torch.sigmoid(mlp(cats, nums)).item()

    # LightGBM
    features  = np.hstack([cat_arr, num_arr[0]]).reshape(1, -1)
    lgbm_prob = float(lgbm.predict(features)[0])

    return mlp_prob, lgbm_prob


# ── Categorical options ───────────────────────────────────────────────────────
WORKCLASS = ['Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov',
             'Local-gov', 'State-gov', 'Without-pay']
MARITAL   = ['Married-civ-spouse', 'Never-married', 'Divorced', 'Separated',
             'Widowed', 'Married-spouse-absent', 'Married-AF-spouse']
OCCUPATION = ['Prof-specialty', 'Craft-repair', 'Exec-managerial', 'Adm-clerical',
              'Sales', 'Other-service', 'Machine-op-inspct', 'Transport-moving',
              'Handlers-cleaners', 'Farming-fishing', 'Tech-support',
              'Protective-serv', 'Priv-house-serv', 'Armed-Forces']
RELATIONSHIP = ['Husband', 'Not-in-family', 'Wife', 'Own-child', 'Unmarried', 'Other-relative']
RACE         = ['White', 'Black', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other']
SEX          = ['Male', 'Female']
COUNTRIES    = ['United-States', 'Mexico', 'Philippines', 'Germany', 'Canada', 'India',
                'England', 'Cuba', 'Jamaica', 'South', 'China', 'Italy', 'Dominican-Republic',
                'Vietnam', 'Guatemala', 'Japan', 'Poland', 'Columbia', 'Taiwan', 'Haiti',
                'Iran', 'Portugal', 'Nicaragua', 'Peru', 'Greece', 'France', 'Ecuador',
                'Ireland', 'Hong', 'Cambodia', 'Laos', 'Thailand', 'Yugoslavia',
                'El-Salvador', 'Hungary', 'Honduras', 'Scotland', 'Trinadad&Tobago',
                'Holand-Netherlands']


# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title='Adult Income Predictor', page_icon='💰', layout='wide')

st.title('💰 Adult Income Predictor')
st.markdown(
    'Enter a person\'s details below. Two models — a **PyTorch MLP** and a **LightGBM** '
    'gradient boosting model — will independently predict whether they earn **>$50K/year**.'
)
st.markdown('---')

mlp, lgbm, cat_cols, num_cols, label_encoders, scaler = load_models()

col1, col2 = st.columns(2)

with col1:
    st.subheader('Personal Info')
    age            = st.slider('Age', 17, 90, 39)
    sex            = st.selectbox('Sex', SEX)
    race           = st.selectbox('Race', RACE)
    native_country = st.selectbox('Native Country', COUNTRIES)
    marital_status = st.selectbox('Marital Status', MARITAL)
    relationship   = st.selectbox('Relationship', RELATIONSHIP)

with col2:
    st.subheader('Work Info')
    workclass      = st.selectbox('Workclass', WORKCLASS)
    occupation     = st.selectbox('Occupation', OCCUPATION)
    education_num  = st.slider('Education Level (1=Preschool → 16=Doctorate)', 1, 16, 13)
    hours_per_week = st.slider('Hours per Week', 1, 99, 40)
    capital_gain   = st.number_input('Capital Gain ($)', min_value=0, max_value=99999, value=0)
    capital_loss   = st.number_input('Capital Loss ($)', min_value=0, max_value=4356, value=0)

st.markdown('---')

if st.button('Predict Income', type='primary', use_container_width=True):
    raw_cat = {
        'workclass':      workclass,
        'marital-status': marital_status,
        'occupation':     occupation,
        'relationship':   relationship,
        'race':           race,
        'sex':            sex,
        'native-country': native_country,
    }
    raw_num = {
        'age':            age,
        'education-num':  education_num,
        'capital-gain':   capital_gain,
        'capital-loss':   capital_loss,
        'hours-per-week': hours_per_week,
    }

    cat_arr, num_arr = preprocess(raw_cat, raw_num, cat_cols, num_cols, label_encoders, scaler)
    mlp_prob, lgbm_prob = predict(mlp, lgbm, cat_arr, num_arr)

    mlp_label  = '>50K' if mlp_prob  >= 0.5 else '<=50K'
    lgbm_label = '>50K' if lgbm_prob >= 0.5 else '<=50K'

    r1, r2 = st.columns(2)

    with r1:
        st.subheader('PyTorch MLP')
        if mlp_label == '>50K':
            st.success(f'**{mlp_label}** — probability {mlp_prob:.1%}')
        else:
            st.info(f'**{mlp_label}** — probability {mlp_prob:.1%}')
        st.progress(mlp_prob)

    with r2:
        st.subheader('LightGBM')
        if lgbm_label == '>50K':
            st.success(f'**{lgbm_label}** — probability {lgbm_prob:.1%}')
        else:
            st.info(f'**{lgbm_label}** — probability {lgbm_prob:.1%}')
        st.progress(lgbm_prob)

    st.markdown('---')
    st.caption(
        'MLP: AUC-ROC 0.913 · LightGBM: AUC-ROC 0.929 · '
        'Trained on UCI Adult Income dataset (32,561 rows)'
    )
