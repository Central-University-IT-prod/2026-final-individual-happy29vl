import os
import json
import yaml
import boto3
import uvicorn
import pandas as pd
import numpy as np
import subprocess
import asyncio
import gc
import glob
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from typing import List
import pickle
import mlflow
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from model import LookalikeModel
from features import FeatureEngineer
from dataset import DatasetBuilder
from cr import CandidateRetriever 

app = FastAPI(title="Look-a-Like Service")

user_features_df = pd.DataFrame()
offers_df = pd.DataFrame()
merchants_df = pd.DataFrame()
brand_embs_df = pd.DataFrame()
blacklist = {} 

model = LookalikeModel()
fe = FeatureEngineer()
db = DatasetBuilder(fe)
retriever = None 

app_state = {
    "pipeline_status": "idle",
    "last_data_version": "v1",
    "trained_on": "v1", 
    "model_version": "1.0",
    "ready": True
}

def save_state():
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/app_state.json", "w") as f:
        json.dump(app_state, f)

def load_state():
    global received_batches
    if os.path.exists("artifacts/app_state.json"):
        with open("artifacts/app_state.json", "r") as f:
            app_state.update(json.load(f))
    if os.path.exists("artifacts/received_batches.log"):
        with open("artifacts/received_batches.log", "r") as f:
            received_batches.update(line.strip() for line in f)

received_batches = set()
received_tables_per_version = {}
file_locks = {}

ALLOWED_TABLES = {
    "people", "segments", "transaction", "offer", "merchant", 
    "financial_account", "offer_seens", "offer_activation", "offer_reward"
}

class LookalikeRequest(BaseModel):
    merchant_id: int
    offer_id: int
    top_n: int = Field(100, ge=1, le=1000)

class LookalikeBatchRequest(BaseModel):
    requests: List[LookalikeRequest]

class CommitRequest(BaseModel):
    version: str

def reload_inference_data():
    global user_features_df, offers_df, merchants_df, blacklist, model, retriever, brand_embs_df
    gc.collect()
    load_state() 
    
    print("   [Inference] Cleaning RAM...")
    user_features_df = pd.DataFrame()
    offers_df = pd.DataFrame()
    merchants_df = pd.DataFrame()
    brand_embs_df = pd.DataFrame()
    retriever = None 
    gc.collect()

    try:
        print("   [Inference] Loading fresh artifacts...")
        if os.path.exists("artifacts/catboost_model.cbm"):
            model.load("artifacts")
            
        if os.path.exists("artifacts/user_features.parquet"):
            user_features_df = pd.read_parquet(
                "artifacts/user_features.parquet", 
                columns=['user_id','segment','gender_cd','age_bucket','tx_count','online_share','recency_days',
                         'u_svd_0','u_svd_1','u_svd_2','u_svd_3','u_svd_4','u_svd_5','u_svd_6','u_svd_7',
                         'u_svd_8','u_svd_9','u_svd_10','u_svd_11']
            )
        
        if os.path.exists("artifacts/offers_refined.parquet"):
            offers_df = pd.read_parquet("artifacts/offers_refined.parquet")
        if os.path.exists("artifacts/merchants_refined.parquet"):
            merchants_df = pd.read_parquet("artifacts/merchants_refined.parquet")
        if os.path.exists("artifacts/blacklist.pkl"):
            with open("artifacts/blacklist.pkl", "rb") as f:
                blacklist = pickle.load(f)
        if os.path.exists("artifacts/brand_embs.parquet"):
            brand_embs_df = pd.read_parquet("artifacts/brand_embs.parquet")

        if os.path.exists("artifacts/tx_dates.parquet") and os.path.exists("artifacts/people_ids.parquet"):
            tx_dates = pd.read_parquet("artifacts/tx_dates.parquet")
            people_ids = pd.read_parquet("artifacts/people_ids.parquet")
            u_embs = pd.read_parquet("artifacts/user_embs.parquet") if os.path.exists("artifacts/user_embs.parquet") else None
            retriever = CandidateRetriever(
                transactions=tx_dates, 
                people=people_ids, 
                user_embs=u_embs, 
                brand_embs=brand_embs_df, 
                offers_df=offers_df, 
                merchants_df=merchants_df
            )
                
        print("   [Inference] RAM warming up: SUCCESS")
    except Exception as e:
        print(f"   [Inference] RAM warming up FAILED: {e}")
    finally:
        gc.collect()

@app.on_event("startup")
def startup_event():
    import time
    for _ in range(10):
        try:
            s3 = boto3.client('s3', endpoint_url='http://minio:9000', aws_access_key_id='minioadmin', aws_secret_access_key='minioadmin')
            s3.create_bucket(Bucket='dvc-artifacts')
            s3.create_bucket(Bucket='mlflow-artifacts')
            print("   [System] S3 Buckets created successfully.")
            break
        except Exception as e:
            print(f"   [System] Waiting for MinIO... ({e})")
            time.sleep(3)
    reload_inference_data()

@app.get("/ready")
def ready(): return {"status": "ok"}

@app.get("/status")
def get_status():
    return {
        "ready": app_state["ready"], 
        "model_version": app_state["model_version"],
        "data_version": app_state["last_data_version"], 
        "pipeline_status": app_state["pipeline_status"]
    }

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(status_code=400, content={"detail": exc.errors(), "body": exc.body})

@app.post("/data/batch")
async def receive_batch(batch: dict):
    version = batch.get("version")
    table = batch.get("table")
    batch_id = batch.get("batch_id")
    records = batch.get("records")

    if not all([version, table, batch_id is not None, records is not None]):
        raise HTTPException(status_code=400, detail="Missing mandatory fields")
    if table not in ALLOWED_TABLES:
        raise HTTPException(status_code=400, detail=f"Unknown table name: {table}")

    if version not in received_tables_per_version: 
        received_tables_per_version[version] = set()
    received_tables_per_version[version].add(table)

    if not records: 
        return {"status": "accepted", "table": table, "batch_id": batch_id}

    batch_key = f"{version}_{table}_{batch_id}"
    if batch_key in received_batches: 
        return {"status": "accepted", "table": table, "batch_id": batch_id}

    data_dir = os.path.join("data", version)
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, f"{table}.csv")
    
    lock_key = f"{version}_{table}"
    if lock_key not in file_locks: 
        file_locks[lock_key] = asyncio.Lock()

    async with file_locks[lock_key]:
        df = pd.DataFrame(records)
        write_header = not os.path.exists(csv_path)
        df.to_csv(csv_path, mode='a', index=False, header=write_header)

    received_batches.add(batch_key)
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/received_batches.log", "a") as f:
        f.write(batch_key + "\n")
    return {"status": "accepted", "table": table, "batch_id": batch_id}

@app.post("/data/commit")
async def commit_data(request: CommitRequest, background_tasks: BackgroundTasks):
    v = request.version
    tables = list(received_tables_per_version.get(v, []))
    if app_state["pipeline_status"] == "running": 
        return {"status": "accepted", "tables_received": tables}
    app_state["pipeline_status"] = "running"
    background_tasks.add_task(run_training_pipeline_task, v)
    return {"status": "accepted", "tables_received": tables}

@app.post("/lookalike")
def get_lookalike(request: LookalikeRequest):
    global user_features_df, offers_df, merchants_df, blacklist, retriever, brand_embs_df
    try:
        if user_features_df.empty or offers_df.empty:
            return {"merchant_id": request.merchant_id, "offer_id": request.offer_id, 
                    "audience": [], "audience_size": 0, 
                    "model_version": app_state["model_version"], "reasons": []}

        curr_offer = offers_df[offers_df['offer_id'] == request.offer_id]
        if curr_offer.empty:
            raise HTTPException(status_code=404, detail="Offer not found")
        
        offer_feats = fe.create_offer_features(curr_offer, merchants_df, is_train=False)
        start_date = curr_offer['start_date'].values[0]

        brand_dk = int(offer_feats['brand_dk'].iloc[0]) if 'brand_dk' in offer_feats.columns else -1
        
        if not brand_embs_df.empty and brand_dk in brand_embs_df['brand_dk'].values:
            b_emb = brand_embs_df[brand_embs_df['brand_dk'] == brand_dk].iloc[0]
            for col in [c for c in brand_embs_df.columns if c != 'brand_dk']:
                offer_feats[col] = b_emb[col]
        else:
            for i in range(12):
                offer_feats[f'b_svd_{i}'] = 0.0

        offer_feats['offer_id'] = request.offer_id

        candidates = None
        if retriever is not None:
            candidates = retriever.get_candidates(request.offer_id, start_date, blacklist, top_k=15000)
            
        if candidates and len(candidates) > 0:
            inf_df = user_features_df[user_features_df['user_id'].isin(candidates)].copy()
        else:
            if 'tx_count' in user_features_df.columns:
                inf_df = user_features_df.nlargest(8000, 'tx_count').copy()
            else:
                inf_df = user_features_df.sample(min(8000, len(user_features_df)), random_state=42).copy()

        inf_df['offer_id'] = request.offer_id
        samples_df = inf_df[['user_id', 'offer_id']].copy()
        final_inf_df = db.merge_features(samples_df, inf_df, offer_feats.copy())

        clients = blacklist.get(request.offer_id, set())
        final_inf_df = final_inf_df[~final_inf_df['user_id'].isin(clients)].copy()

        if final_inf_df.empty:
            final_inf_df = user_features_df.sample(min(1000, len(user_features_df)), random_state=42).copy()
            final_inf_df['offer_id'] = request.offer_id
            final_inf_df = db.merge_features(final_inf_df[['user_id', 'offer_id']], final_inf_df, offer_feats.copy())

        missing_cols = {col: 0.0 if col not in getattr(model, 'cat_features', []) else "Unknown" 
                       for col in getattr(model, 'feature_names', []) if col not in final_inf_df.columns}
        if missing_cols:
            final_inf_df = final_inf_df.assign(**missing_cols)

        X = final_inf_df[model.feature_names]
        final_inf_df['score'] = model.predict_score(X)
        top_df = final_inf_df.sort_values('score', ascending=False).head(request.top_n)

        reasons_data = []
        if not top_df.empty:
            try:
                shap_vals = model.explain_predictions(top_df.head(3)[model.feature_names])
                for row_shap in shap_vals:
                    top_idx = np.argsort(-np.abs(row_shap))[:3]
                    reasons_data.append([
                        {"feature": model.feature_names[i], "impact": round(float(row_shap[i]), 4)}
                        for i in top_idx
                    ])
            except:
                if hasattr(model, 'get_feature_importance'):
                    imp = model.get_feature_importance().head(3)
                    reasons_data = [[{"feature": row['feature'], "impact": round(float(row['importance']), 4)} 
                                   for _, row in imp.iterrows()]]

        return {
            "merchant_id": request.merchant_id,
            "offer_id": request.offer_id,
            "model_version": app_state["model_version"],
            "audience_size": len(top_df),
            "audience": [{"user_id": int(u), "score": round(float(s), 4)} for u, s in zip(top_df['user_id'], top_df['score'])],
            "reasons": reasons_data[0] if reasons_data else []
        }
    except HTTPException: 
        raise
    except Exception as e: 
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/lookalike/batch")
def get_lookalike_batch(request: LookalikeBatchRequest):
    results = []
    for req in request.requests:
        res = get_lookalike(req)
        results.append(res)
    return {"results": results}

@app.get("/model/info")
def model_info():
    features_count = 0
    map_100 = 0.0
    meta_path = "artifacts/model_meta.json"
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
            features_count = len(meta.get("feature_names", []))
            map_100 = meta.get("map_at_100", 0.0)
    return {
        "model_name": "lookalike-catboost", 
        "model_version": app_state["model_version"],
        "trained_on": app_state["trained_on"], 
        "features_count": features_count,
        "train_metrics": {"map_at_100": map_100}
    }

@app.get("/monitoring/drift")
def get_drift():
    v = app_state["last_data_version"]
    report_path = f"data/{v}/drift_report.json"
    if os.path.exists(report_path):
        with open(report_path, "r") as f: return json.load(f)
    return {"drift_detected": False, "drift_score": 0.0, "action_taken": "skipped"}

@app.get("/monitoring/data-quality")
def get_dq():
    v = app_state["last_data_version"]
    report_path = f"data/{v}/dq_report.json"
    if os.path.exists(report_path):
        with open(report_path, "r") as f: return json.load(f)
    return {"version": v, "valid": False, "checks_total": 0, "checks_passed": 0, "checks_failed": 0, "failed_checks": []}

@app.get("/experiments")
def get_experiments():
    try:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        experiment = mlflow.get_experiment_by_name("lookalike_experiment")
        if not experiment: return {"experiments": []}
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        experiments_list = []
        for _, row in runs.iterrows():
            experiments_list.append({
                "run_id": row.get("run_id", "unknown"),
                "data_version": row.get("tags.trained_on", "v1"),
                "model_version": row.get("tags.model_version", "1.0"),
                "metrics": {"map_at_100": row.get("metrics.map_at_100", 0.0)},
                "timestamp": row.get("start_time", "").isoformat() if hasattr(row.get("start_time"), 'isoformat') else "2026-01-01T00:00:00"
            })
        return {"experiments": experiments_list}
    except Exception: return {"experiments": []}

def run_training_pipeline_task(version: str):
    try:
        app_state["pipeline_status"] = "running"
        save_state()

        ref_version = app_state.get("trained_on", "v1")
        
        curr_dir = f"data/{version}"
        prev_dir = f"data/{ref_version}"
        os.makedirs(curr_dir, exist_ok=True)
        
        if prev_dir != curr_dir and os.path.exists(prev_dir):
            for table in ALLOWED_TABLES:
                curr_file = os.path.join(curr_dir, f"{table}.csv")
                prev_file = os.path.join(prev_dir, f"{table}.csv")
                if not os.path.exists(curr_file) and os.path.exists(prev_file):
                    import shutil
                    shutil.copy2(prev_file, curr_file)
                elif os.path.exists(curr_file) and os.path.exists(prev_file):
                    try:
                        df_prev = pd.read_csv(prev_file)
                        df_curr = pd.read_csv(curr_file)
                        pd.concat([df_prev, df_curr]).drop_duplicates().to_csv(curr_file, index=False)
                    except: pass

        with open("params.yaml", "w") as f: 
            yaml.dump({"pipeline": {"data_version": version, "reference_version": ref_version, "model_version": f"{version}.0"}}, f)

        csv_files = glob.glob(f"data/{version}/*.csv")
        if csv_files:
            subprocess.run(["dvc", "add"] + csv_files, check=False, capture_output=True)

        subprocess.run(["dvc", "repro"], check=False, capture_output=True)
        subprocess.run(["dvc", "push"], check=False, capture_output=True)

        app_state["last_data_version"] = version
        
        dq_path = f"data/{version}/dq_report.json"
        if os.path.exists(dq_path):
            with open(dq_path) as f:
                if not json.load(f).get("valid", False):
                    print("   [MLOps] Invalid data → skipped")
                    app_state["pipeline_status"] = "idle"
                    save_state()
                    reload_inference_data()
                    return

        drift_path = f"data/{version}/drift_report.json"
        if os.path.exists(drift_path):
            with open(drift_path) as f:
                drift = json.load(f)
                if drift.get("action_taken") == "retrained":
                    app_state["trained_on"] = version
                    app_state["model_version"] = f"{version}.0"

        save_state()
        reload_inference_data()
        print(f"   [MLOps] Pipeline for {version} finished successfully")

    except Exception as e:
        print(f"Pipeline error: {e}")
    finally:
        app_state["pipeline_status"] = "idle"
        save_state()
        gc.collect()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=80)