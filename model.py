import numpy as np
import pandas as pd
import os
import json
from catboost import CatBoostClassifier, Pool

class LookalikeModel:
    def __init__(self, model_params=None):
        self.default_params = {
            'iterations': 500,
            'learning_rate': 0.05,
            'depth': 7,
            'loss_function': 'Logloss',
            'eval_metric': 'AUC',
            'task_type': 'CPU',
            'early_stopping_rounds': 50,
            'thread_count': 3,
            'verbose': 50,
            'task_type': 'CPU',
            'used_ram_limit': '3gb'
        }
        
        if model_params:
            self.default_params.update(model_params)
            
        self.model = CatBoostClassifier(**self.default_params)
        self.feature_names = []
        self.cat_features = []
        self.is_fitted = False

    def fit(self, X_train, y_train, group_id_train=None, X_val=None, y_val=None, group_id_val=None):
        self.feature_names = list(X_train.columns)
        self.cat_features = [
            col for col in X_train.columns 
            if X_train[col].dtype == 'object' or X_train[col].dtype.name == 'category'
        ]
        
        print(f"   [LookalikeModel] Training Classifier on {len(X_train)} rows. "
              f"Features: {len(self.feature_names)}, Cat: {len(self.cat_features)}")

        self.train_pool = Pool(
            data=X_train, 
            label=y_train, 
            cat_features=self.cat_features
        )
        
        eval_set = None
        if X_val is not None:
            eval_set = Pool(
                data=X_val, 
                label=y_val, 
                cat_features=self.cat_features
            )
            
        self.model.fit(self.train_pool, eval_set=eval_set)
        self.is_fitted = True
        print("   [LookalikeModel] Training finished.")

    def predict_score(self, X):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet!")
            
        X_ordered = X[self.feature_names]
        probabilities = self.model.predict_proba(X_ordered)[:, 1] 
        return probabilities

    def explain_predictions(self, X):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet!")
            
        X_ordered = X[self.feature_names]
        pool = Pool(data=X_ordered, cat_features=self.cat_features)
        shap_values = self.model.get_feature_importance(pool, type='ShapValues')
        return shap_values[:, :-1]

    def get_feature_importance(self):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted yet!")
            
        importances = self.model.get_feature_importance()
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)

    def save(self, path, metrics=None):
        if not os.path.exists(path):
            os.makedirs(path)
        model_path = os.path.join(path, "catboost_model.cbm")
        self.model.save_model(model_path)
        
        meta = {
            "feature_names": self.feature_names, 
            "cat_features": self.cat_features,
            "map_at_100": metrics.get("map_at_100", 0.0) if metrics else 0.0
        }
        with open(os.path.join(path, "model_meta.json"), "w") as f:
            json.dump(meta, f)
        print(f"   [LookalikeModel] Saved to {path}")

    def load(self, path):
        model_path = os.path.join(path, "catboost_model.cbm")
        meta_path = os.path.join(path, "model_meta.json")
        if not os.path.exists(model_path) or not os.path.exists(meta_path):
            raise FileNotFoundError(f"Model files not found in {path}")
        self.model.load_model(model_path)
        with open(meta_path, "r") as f:
            meta = json.load(f)
            self.feature_names = meta["feature_names"]
            self.cat_features = meta["cat_features"]
        self.is_fitted = True
        print(f"   [LookalikeModel] Loaded from {path}")