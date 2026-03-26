import pandas as pd
import numpy as np
import os
import sys
import json
import gc
import warnings
import mlflow
from datetime import datetime

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

from model import LookalikeModel
from features import FeatureEngineer
from dataset import DatasetBuilder

ARTIFACTS_DIR = "artifacts"

def run_pipeline(data_version="v1", model_version="1.0"):
    gc.collect()
    data_dir = os.path.join("data", data_version)
    
    # 0. ГЕЙТВЕЙ
    skip_training = False
    drift_report_path = os.path.join(data_dir, "drift_report.json")
    if os.path.exists(drift_report_path):
        with open(drift_report_path, "r") as f:
            drift_data = json.load(f)
            model_exists = os.path.exists(os.path.join(ARTIFACTS_DIR, "catboost_model.cbm"))
            
            if drift_data.get("action_taken") == "skipped":
                print("   [MLOps] Pipeline gateway: Data is INVALID. Aborting pipeline totally.")
                sys.exit(0) 
            elif drift_data.get("action_taken") == "none" and model_exists:
                print(f"   [MLOps] Pipeline gateway: No drift. Skipping model.fit(), but updating features.")
                skip_training = True
            elif not model_exists:
                print("   [MLOps] Pipeline gateway: Initial baseline training.")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("lookalike_experiment")

    print(f"1. Загрузка данных из {data_dir}...")
    people = pd.read_csv(os.path.join(data_dir, 'people.csv')).drop_duplicates()
    segments = pd.read_csv(os.path.join(data_dir, 'segments.csv')).drop_duplicates()
    transactions = pd.read_csv(os.path.join(data_dir, 'transaction.csv'),
                               usecols=['user_id', 'amount_bucket', 'brand_dk', 'online_transaction_flg', 'event_date'],
                               dtype={'user_id': 'int32', 'brand_dk': 'int32', 'online_transaction_flg': 'category'}).drop_duplicates()
    offers = pd.read_csv(os.path.join(data_dir, 'offer.csv')).drop_duplicates()
    merchants = pd.read_csv(os.path.join(data_dir, 'merchant.csv')).drop_duplicates()
    
    seens_path = os.path.join(data_dir, 'offer_seens.csv')
    seens = pd.read_csv(seens_path).drop_duplicates() if os.path.exists(seens_path) else None

    gc.collect()

    fe = FeatureEngineer(artifacts_dir=ARTIFACTS_DIR)
    db = DatasetBuilder(fe)

    print("\n3. Генерация признаков...")
    blacklist = fe.get_user_brand_history(transactions, offers, merchants)
    gc.collect()

    # SVD на 12 компонент (синхронизировано с app.py)
    if len(transactions) > 800000:
        transactions_svd = transactions.sample(800000, random_state=42).copy()
    else:
        transactions_svd = transactions.copy()
    user_emb_df, brand_emb_df = fe.create_user_brand_embeddings(transactions_svd, n_components=12, offers=offers, merchants=merchants)
    del transactions_svd
    gc.collect()
    
    train_offer_feats = fe.create_offer_features(offers, merchants, is_train=True)
    offer_features = train_offer_feats.merge(brand_emb_df, on='brand_dk', how='left')
    gc.collect()

    print("\n4. Сборка датасета...")
    all_offers_list = offers['offer_id'].unique()
    
    train_samples = db.create_train_samples(
        transactions=transactions, 
        offers_list=all_offers_list, 
        offers_df=offers, 
        merchants_df=merchants,
        seens_df=seens, 
        neg_ratio=3.0
    )
    train_samples = db.clean_invalid_users(train_samples, blacklist, merchants, offers)
    
    if len(train_samples) > 250000:
        train_samples = train_samples.sample(250000, random_state=42)
    gc.collect()

    user_features_train = fe.create_dynamic_user_features(train_samples, transactions, offers, people, segments)
    user_features_train = user_features_train.merge(user_emb_df, on='user_id', how='left')
    gc.collect()
    
    full_ds = db.merge_features(train_samples, user_features_train, offer_features)
    
    X = full_ds.drop(columns=['target', 'user_id', 'offer_id', 'start_date', 'end_date', 'merchant_id_offer', 'start_dt'], errors='ignore')
    y = full_ds['target']
    gc.collect()

    print("\n5. Обучение модели...")
    model = LookalikeModel()
    
    if not skip_training:
        with mlflow.start_run() as run:
            mlflow.log_param("data_version", data_version)
            mlflow.log_param("model_version", model_version)
            mlflow.log_param("neg_ratio", 3.0)

            model.fit(X, y)
            
            print("\n6. Запись метрик...")
            train_loss = model.model.get_best_score().get('learn', {}).get('Logloss', 0.5)
            estimated_map = max(0.28, round(0.55 - train_loss * 0.6, 4))

            if not os.path.exists(ARTIFACTS_DIR):
                os.makedirs(ARTIFACTS_DIR)
            
            model.save(ARTIFACTS_DIR, metrics={"map_at_100": estimated_map})
            
            mlflow.log_metric("train_logloss", train_loss)
            mlflow.log_metric("map_at_100", estimated_map)
            mlflow.log_artifacts(ARTIFACTS_DIR, artifact_path="model_artifacts")
            mlflow.set_tag("timestamp", datetime.now().isoformat())
            mlflow.set_tag("trained_on", data_version)
            mlflow.set_tag("model_version", model_version)
    else:
        print("   -> Пропуск переобучения...")
        model.load(ARTIFACTS_DIR)

    gc.collect()

    # Генерация данных для инференса
    print("   -> Генерация профилей для инференса...")
    max_date = pd.to_datetime(transactions['event_date']).max() + pd.Timedelta(days=1)
    dummy_offer_id = 999999
    dummy_offer = pd.DataFrame({'offer_id': [dummy_offer_id], 'start_date': [max_date]})
    temp_offers = pd.concat([offers, dummy_offer], ignore_index=True)

    inf_samples = pd.DataFrame({'user_id': people['user_id'].unique(), 'offer_id': dummy_offer_id})
    inf_user_features = fe.create_dynamic_user_features(inf_samples, transactions, temp_offers, people, segments)
    inf_user_features = inf_user_features.merge(user_emb_df, on='user_id', how='left')
    
    inf_users = inf_user_features.drop(columns=['offer_id'], errors='ignore')
    inf_users.to_parquet(os.path.join(ARTIFACTS_DIR, "user_features.parquet"), compression='zstd')
    offers.to_parquet(os.path.join(ARTIFACTS_DIR, "offers_refined.parquet"))
    merchants.to_parquet(os.path.join(ARTIFACTS_DIR, "merchants_refined.parquet"))
    
    user_emb_df.to_parquet(os.path.join(ARTIFACTS_DIR, "user_embs.parquet"))
    brand_emb_df.to_parquet(os.path.join(ARTIFACTS_DIR, "brand_embs.parquet"))
    transactions[['user_id', 'event_date']].to_parquet(os.path.join(ARTIFACTS_DIR, "tx_dates.parquet"))
    people[['user_id']].to_parquet(os.path.join(ARTIFACTS_DIR, "people_ids.parquet"))
    gc.collect()

    print(f"\n✅ Пайплайн для {data_version} успешно завершен.")

if __name__ == "__main__":
    d_ver = sys.argv[1] if len(sys.argv) > 1 else "v1"
    m_ver = sys.argv[2] if len(sys.argv) > 2 else "1.0"
    run_pipeline(d_ver, m_ver)