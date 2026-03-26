import os
import sys
import json
import pandas as pd
import numpy as np

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.pipeline.column_mapping import ColumnMapping

def get_user_behavior(data_dir):
    try:
        tx = pd.read_csv(os.path.join(data_dir, "transaction.csv"))
        people = pd.read_csv(os.path.join(data_dir, "people.csv"))
        segments = pd.read_csv(os.path.join(data_dir, "segments.csv"))

        tx_counts = tx.groupby('user_id').size().reset_index(name='tx_freq')
        tx_amounts = tx.groupby('user_id')['amount_bucket'].last().reset_index()

        df = people[['user_id', 'age_bucket', 'gender_cd']].merge(segments[['user_id', 'segment']], on='user_id', how='left')
        df = df.merge(tx_counts, on='user_id', how='left')
        df = df.merge(tx_amounts, on='user_id', how='left')
        
        df.fillna({'tx_freq': 0, 'segment': 'unknown', 'amount_bucket': '0-100'}, inplace=True)
        return df
    except Exception as e:
        print(f"   [Drift] Ошибка при чтении данных: {e}")
        return pd.DataFrame()

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Использование: python check_drift.py <ref_version> <curr_version>")
        sys.exit(1)

    ref_ver = sys.argv[1]
    curr_ver = sys.argv[2]

    ref_dir = os.path.join("data", ref_ver)
    curr_dir = os.path.join("data", curr_ver)
    report_save_path = os.path.join(curr_dir, "drift_report.json")
    dq_report_path = os.path.join(curr_dir, "dq_report.json")

    os.makedirs(curr_dir, exist_ok=True)

    # 1. ГЕЙТВЕЙ КАЧЕСТВА ДАННЫХ
    is_valid = True
    if os.path.exists(dq_report_path):
        with open(dq_report_path, "r") as f:
            dq_data = json.load(f)
            is_valid = dq_data.get("valid", True)
    
    if not is_valid:
        print("   [Drift] Валидация провалена на предыдущем шаге. Пропуск проверки дрейфа (action_taken: skipped).")
        result = {"drift_detected": False, "drift_score": 0.0, "action_taken": "skipped"}
        with open(report_save_path, "w") as f:
            json.dump(result, f, indent=4)
        sys.exit(0)

    # 2. ЕСЛИ ДАННЫЕ ВАЛИДНЫ — СЧИТАЕМ ДРЕЙФ
    ref_df = get_user_behavior(ref_dir)
    curr_df = get_user_behavior(curr_dir)

    if len(ref_df) < 10 or len(curr_df) < 10:
        print("   [Drift] Слишком мало данных для анализа. Пропуск (action_taken: skipped).")
        result = {"drift_detected": False, "drift_score": 0.0, "action_taken": "skipped"}
        with open(report_save_path, "w") as f:
            json.dump(result, f, indent=4)
        sys.exit(0)

    cat_features = ['age_bucket', 'gender_cd', 'segment', 'amount_bucket']
    column_mapping = ColumnMapping()
    column_mapping.categorical_features = cat_features
    column_mapping.numerical_features = ['tx_freq']

    try:
        report = Report(metrics=[DataDriftPreset(drift_share=0.15)])
        report.run(reference_data=ref_df, current_data=curr_df, column_mapping=column_mapping)
        
        res_dict = report.as_dict()
        is_drift = res_dict["metrics"][0]["result"]["dataset_drift"]
        score = res_dict["metrics"][0]["result"]["share_of_drifted_columns"]
        
        action = "retrained" if is_drift else "none"
        
        api_response = {
            "drift_detected": bool(is_drift),
            "drift_score": round(float(score), 4),
            "action_taken": action
        }
        
        with open(report_save_path, "w") as f:
            json.dump(api_response, f, indent=4)
            
        print(f"   [Drift] Отчет сохранен в {report_save_path}. Action: {action}")
    except Exception as e:
        print(f"   [Drift] Неожиданная ошибка при расчете: {e}")
        api_response = {"drift_detected": False, "drift_score": 0.0, "action_taken": "skipped"}
        with open(report_save_path, "w") as f:
            json.dump(api_response, f, indent=4)

    sys.exit(0)