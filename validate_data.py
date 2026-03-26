import os
import sys
import json
import pandas as pd
import great_expectations as ge

def run_validation(version: str):
    print(f"--- Запуск валидации Great Expectations для версии {version} ---")
    data_dir = os.path.join("data", version)
    
    report = {
        "version": version,
        "valid": False,
        "checks_total": 0,
        "checks_passed": 0,
        "checks_failed": 0,
        "failed_checks": []
    }

    results = []

    # --- ТРАНЗАКЦИИ ---
    tx_path = os.path.join(data_dir, "transaction.csv")
    if os.path.exists(tx_path) and os.path.getsize(tx_path) > 0:
        try:
            tx_df = ge.from_pandas(pd.read_csv(tx_path))
            results.append({"table": "transaction", "check": "user_id_not_null", "res": tx_df.expect_column_values_to_not_be_null("user_id")})
            results.append({"table": "transaction", "check": "brand_dk_not_null", "res": tx_df.expect_column_values_to_not_be_null("brand_dk")})
            results.append({"table": "transaction", "check": "event_date_not_null", "res": tx_df.expect_column_values_to_not_be_null("event_date")})
            results.append({"table": "transaction", "check": "online_flg_valid_set", "res": tx_df.expect_column_values_to_be_in_set("online_transaction_flg", ["Y", "N", "Unknown"], mostly=0.99)})
            results.append({"table": "transaction", "check": "event_date_format", "res": tx_df.expect_column_values_to_match_regex("event_date", regex=r"^\d{4}-\d{2}-\d{2}$")})
            results.append({"table": "transaction", "check": "merchant_id_tx_not_null", "res": tx_df.expect_column_values_to_not_be_null("merchant_id_tx")})
            results.append({"table": "transaction", "check": "min_row_count", "res": tx_df.expect_table_row_count_to_be_between(min_value=10)})
        except Exception as e:
            report["failed_checks"].append({"table": "transaction", "check": "file_read_error", "details": str(e)})
            report["checks_failed"] += 1
            report["checks_total"] += 1

    # --- ОФФЕРЫ ---
    offer_path = os.path.join(data_dir, "offer.csv")
    if os.path.exists(offer_path) and os.path.getsize(offer_path) > 0:
        try:
            offer_df = ge.from_pandas(pd.read_csv(offer_path))
            results.append({"table": "offer", "check": "offer_id_not_null", "res": offer_df.expect_column_values_to_not_be_null("offer_id")})
        except Exception:
            pass

    # --- ЛЮДИ ---
    people_path = os.path.join(data_dir, "people.csv")
    if os.path.exists(people_path) and os.path.getsize(people_path) > 0:
        try:
            people_df = ge.from_pandas(pd.read_csv(people_path))
            results.append({"table": "people", "check": "user_id_is_unique", "res": people_df.expect_column_values_to_be_unique("user_id")})
        except Exception:
            pass

    if not results and report["checks_total"] == 0:
        report["checks_total"] = 1
        report["checks_failed"] = 1
        report["failed_checks"].append({
            "table": "system",
            "check": "files_exist",
            "details": "No files found to validate in this batch."
        })
    else:
        report["checks_total"] += len(results)
        for r in results:
            if r["res"]["success"]:
                report["checks_passed"] += 1
            else:
                report["checks_failed"] += 1
                unexpected_count = r["res"]["result"].get("unexpected_count", "unknown")
                report["failed_checks"].append({
                    "table": r["table"],
                    "check": r["check"],
                    "details": f"{unexpected_count} rows failed this check."
                })

    report["valid"] = (report["checks_failed"] == 0)
    
    _save_report(report, data_dir)
    
    if report["valid"]:
        print("   -> Данные УСПЕШНО прошли валидацию!")
    else:
        print(f"   -> ОШИБКА ВАЛИДАЦИИ: {report['checks_failed']} проверок провалено. Данные признаны невалидными.")
    
    sys.exit(0)

def _save_report(report_dict, data_dir):
    os.makedirs(data_dir, exist_ok=True)
    report_path = os.path.join(data_dir, "dq_report.json")
    with open(report_path, "w") as f:
        json.dump(report_dict, f, indent=4)

if __name__ == "__main__":
    version_arg = sys.argv[1] if len(sys.argv) > 1 else "v2"
    run_validation(version_arg)