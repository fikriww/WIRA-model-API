import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# Patch Dense to ignore quantization_config from older Keras versions
original_from_config = tf.keras.layers.Dense.from_config

@classmethod
def patched_from_config(cls, config):
    config.pop('quantization_config', None)
    # call the original classmethod
    return original_from_config.__func__(cls, config)

tf.keras.layers.Dense.from_config = patched_from_config
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import os

# --- 1. Load Data & Models (Global State) ---
# Pastikan file-file ini berada di direktori yang sama dengan main.py saat deployment
try:
    # Load Dataset Master
    df = pd.read_excel('Dataset_Jalan_Semarang_Imputasi (1).xlsx')
    
    # Compute Ratio_Competitor_Avg if missing
    if 'Ratio_Competitor_Avg' not in df.columns:
        df_scaled_all = pd.read_excel('folder_scaled/df_scaled.xlsx')
        comp_ratios = [c for c in df_scaled_all.columns if 'comp_ratio_' in c]
        df['Ratio_Competitor_Avg'] = df_scaled_all[comp_ratios].mean(axis=1)
    
    # Load Scaler & Model
    scaler_mlp = joblib.load('scaler_hybrid_mlp.pkl')
    model = tf.keras.models.load_model('hybrid_model_fcm_mlp.keras')
    print("✅ Model & Data loaded successfully!")
except Exception as e:
    import traceback
    print(f"⚠️ Error loading models/data: {e}")
    traceback.print_exc()
    print("Make sure the dataset, scaler, and .keras model are in the same folder.")

# --- 2. Initialize FastAPI ---
app = FastAPI(
    title="Semarang Business Recommendation API",
    description="API untuk merekomendasikan lokasi bisnis menggunakan Hybrid Model (FCM + MLP)",
    version="1.0.0"
)

# --- 3. Pydantic Schemas ---
class RecommendationRequest(BaseModel):
    street_name: str
    biz_type: str

# --- 4. Core Prediction Logic ---
def get_hybrid_recommendation_api(street_name, biz_type):
    biz_type = biz_type.lower()
    output_key = f'output_{biz_type}'

    if output_key not in model.output_names:
        return {"status": "error", "message": f"Jenis bisnis '{biz_type}' tidak dikenali.", "data": None}

    street_data = df[df['nama_jalan'].str.contains(street_name, case=False, na=False)]
    if street_data.empty:
        return {"status": "error", "message": f"Jalan '{street_name}' tidak ditemukan.", "data": None}

    target_idx = street_data.index[0]
    exact_street_name = street_data.loc[target_idx, 'nama_jalan']

    X_cols = ['lat_centroid', 'lng_centroid', 'lebar_m', 'Ratio_Competitor_Avg']
    features_all = df[X_cols].values
    features_all_scaled = scaler_mlp.transform(features_all)

    predictions_all = model.predict(features_all_scaled, verbose=0)
    hybrid_probs = predictions_all[output_key].flatten() * 100
    target_score = float(hybrid_probs[target_idx])

    # Feature importances
    scaled_file = f'folder_scaled/df_scaled_{biz_type}.xlsx'
    if not os.path.exists(scaled_file):
        return {"status": "error", "message": f"Data fitur bisnis '{biz_type}' tidak ditemukan di folder_scaled/.", "data": None}

    df_biz = pd.read_excel(scaled_file)
    cols_5X = ['traffic_score', 'transit_score', f'poi_score_{biz_type}', f'competitor_{biz_type}', f'comp_ratio_{biz_type}']
    X_5 = df_biz[cols_5X].values
    scaler_5 = StandardScaler()
    X_5_scaled = scaler_5.fit_transform(X_5)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_5_scaled, hybrid_probs)
    importances = rf.feature_importances_ * 100

    bobot_dict = {
        "traffic_score": float(round(importances[0], 2)),
        "transit_score": float(round(importances[1], 2)),
        "poi_score": float(round(importances[2], 2)),
        "competitor": float(round(importances[3], 2)),
        "comp_ratio": float(round(importances[4], 2))
    }

    def get_feature_scores(idx):
        feats = df_biz.loc[idx, cols_5X]
        return {
            "traffic_score": float(round(feats.iloc[0] * 100, 2)),
            "transit_score": float(round(feats.iloc[1] * 100, 2)),
            "poi_score": float(round(feats.iloc[2] * 100, 2)),
            "competitor": float(round(feats.iloc[3] * 100, 2)),
            "comp_ratio": float(round(feats.iloc[4] * 100, 2))
        }

    df_temp = df.copy()
    df_temp['Hybrid_Score'] = hybrid_probs
    df_alternatives = df_temp.drop(target_idx).sort_values(by='Hybrid_Score', ascending=False).head(2)

    alternatif_list = []
    for i, (idx, row) in enumerate(df_alternatives.iterrows(), 1):
        alternatif_list.append({
            "peringkat": i,
            "nama_jalan": str(row['nama_jalan']),
            "kecamatan": str(row['kecamatan']),
            "skor_potensi_persen": float(round(row['Hybrid_Score'], 2)),
            "bobot_fitur": bobot_dict,
            "nilai_fitur_jalan": get_feature_scores(idx)
        })

    response_payload = {
        "status": "success",
        "message": "Rekomendasi berhasil digenerate.",
        "data": {
            "target_jalan": exact_street_name,
            "jenis_bisnis": biz_type,
            "skor_potensi_persen": float(round(target_score, 2)),
            "bobot_fitur": bobot_dict,
            "nilai_fitur_jalan": get_feature_scores(target_idx),
            "rekomendasi_alternatif": alternatif_list
        }
    }
    return response_payload

# --- 5. API Endpoints ---
@app.post("/api/recommend")
def get_recommendation(req: RecommendationRequest):
    result = get_hybrid_recommendation_api(req.street_name, req.biz_type)
    return result

@app.get("/")
def root():
    return {"message": "Semarang Business Recommendation API is running! Use POST /api/recommend"}
