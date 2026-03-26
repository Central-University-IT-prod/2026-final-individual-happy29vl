import pandas as pd
import numpy as np
import gc
import pickle
import os
import scipy.sparse as sp  
from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer
from sklearn.decomposition import TruncatedSVD
import duckdb
class FeatureEngineer:
    def __init__(self, artifacts_dir="artifacts"):
        self.artifacts_dir = artifacts_dir
        self.tfidf = None
        self.svd = None
        
        self.bucket_map = {
            '0-100': 50, '100-500': 300, '500-1k': 750, 
            '1k-5k': 3000, '5k-10k': 7500, '10k-50k': 30000, 
            '50k+': 60000, 'nan': 0
        }
        
        self.flag_map = {
            'vip': 1, 'not_vip': 0, 
            'auto': 1, 'not_auto': 0, 
            'traveler': 1, 'not_traveler': 0,
            'entrepreneur': 1, 'not_entrepreneur': 0
        }

    def _optimize_floats(self, df):
        for col in df.select_dtypes(include=['float64']).columns:
            df[col] = df[col].astype('float32')
        for col in df.select_dtypes(include=['int64']).columns:
            df[col] = df[col].astype('int32')
        return df

    def create_user_brand_embeddings(self, transactions, n_components=12, offers=None, merchants=None):
        print(f"   [FeatureEngineer] Building TF-IDF + SVD User-Brand (k={n_components})...")
        
        tx = transactions[['user_id', 'brand_dk', 'event_date']].copy()
        tx = tx.dropna(subset=['brand_dk']) # Защита
        tx['event_date'] = pd.to_datetime(tx['event_date'])
        
        if offers is not None and merchants is not None:
            brand_dates = offers[['merchant_id_offer', 'start_date']].merge(
                merchants[['merchant_id_offer', 'brand_dk']], on='merchant_id_offer'
            )
            brand_dates['start_date'] = pd.to_datetime(brand_dates['start_date'])
            min_brand_dates = brand_dates.groupby('brand_dk')['start_date'].min().reset_index()
            min_brand_dates.rename(columns={'start_date': 'brand_offer_start'}, inplace=True)
            
            tx = tx.merge(min_brand_dates, on='brand_dk', how='left')
            safe_tx = tx[(tx['event_date'] < tx['brand_offer_start']) | (tx['brand_offer_start'].isna())].copy()
            
            dropped = len(tx) - len(safe_tx)
            print(f"   -> [SVD] Removed {dropped} future transactions to prevent leakage.")
        else:
            safe_tx = tx.copy()

        grouped = safe_tx.groupby(['user_id', 'brand_dk']).size().reset_index(name='weight')
        
        u_unique = grouped['user_id'].unique()
        b_unique = grouped['brand_dk'].unique()
        
        u_map = {uid: i for i, uid in enumerate(u_unique)}
        b_map = {bid: i for i, bid in enumerate(b_unique)}
        
        row = grouped['user_id'].map(u_map).values
        col = grouped['brand_dk'].map(b_map).values
        data = np.log1p(grouped['weight'].values.astype(np.float32))
        
        mat = sp.coo_matrix((data, (row, col)), shape=(len(u_unique), len(b_unique))).tocsr()
        
        tfidf = TfidfTransformer()
        mat_tfidf = tfidf.fit_transform(mat)
        
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        user_embs = svd.fit_transform(mat_tfidf) 
        brand_embs = svd.components_.T
        
        user_emb_df = pd.DataFrame(user_embs, columns=[f'u_svd_{i}' for i in range(n_components)])
        user_emb_df['user_id'] = u_unique
        
        brand_emb_df = pd.DataFrame(brand_embs, columns=[f'b_svd_{i}' for i in range(n_components)])
        brand_emb_df['brand_dk'] = b_unique
        
        return self._optimize_floats(user_emb_df), self._optimize_floats(brand_emb_df)

    def create_dynamic_user_features(self, samples_df, transactions, offers, people, segments):
            print("   [FeatureEngineer] Starting Point-in-Time Feature Aggregation via DuckDB...")
            
            # 1. Подготовка базовых таблиц
            offers_dates = offers[['offer_id', 'start_date']].copy()
            offers_dates['start_dt'] = pd.to_datetime(offers_dates['start_date'])
            
            tx = transactions[['user_id', 'amount_bucket', 'brand_dk', 'online_transaction_flg', 'event_date']].copy()
            tx['event_date'] = pd.to_datetime(tx['event_date'])
            tx['estimated_amt'] = tx['amount_bucket'].map(self.bucket_map).fillna(0).astype('int32')
            tx['is_online'] = (tx['online_transaction_flg'] == 'Y').astype('int8')
            tx['is_weekend'] = tx['event_date'].dt.dayofweek.isin([5, 6]).astype('int8')

            df_base = samples_df[['user_id', 'offer_id']].merge(offers_dates, on='offer_id', how='left')
            
            # 2. Быстрая агрегация через DuckDB
            query = """
                SELECT 
                    b.offer_id,
                    b.user_id,
                    b.start_dt,
                    SUM(t.estimated_amt) AS total_spend,
                    MAX(t.estimated_amt) AS max_check,
                    AVG(t.estimated_amt) AS avg_check,
                    CAST(COUNT(t.estimated_amt) AS INTEGER) AS tx_count,
                    CAST(COUNT(DISTINCT t.brand_dk) AS INTEGER) AS unique_brands,
                    AVG(t.is_online) AS online_share,
                    AVG(t.is_weekend) AS weekend_share,
                    MIN(t.event_date) AS first_tx_date,
                    MAX(t.event_date) AS last_tx_date
                FROM df_base b
                LEFT JOIN tx t 
                    ON b.user_id = t.user_id 
                    AND t.event_date < b.start_dt
                GROUP BY b.offer_id, b.user_id, b.start_dt
            """
            
            user_aggs = duckdb.query(query).to_df()

            # 3. Досчитываем производные фичи
            if not user_aggs.empty:
                user_aggs['first_tx_date'] = pd.to_datetime(user_aggs['first_tx_date'])
                user_aggs['last_tx_date'] = pd.to_datetime(user_aggs['last_tx_date'])
                
                user_aggs['lifespan_days'] = (user_aggs['last_tx_date'] - user_aggs['first_tx_date']).dt.days.clip(lower=1)
                user_aggs['tx_frequency'] = user_aggs['tx_count'] / user_aggs['lifespan_days']
                user_aggs['recency_days'] = (user_aggs['start_dt'] - user_aggs['last_tx_date']).dt.days.clip(lower=0)
                
                user_aggs = user_aggs.drop(columns=['first_tx_date', 'last_tx_date', 'lifespan_days', 'start_dt'])
            else:
                user_aggs = pd.DataFrame(columns=['user_id', 'offer_id', 'total_spend', 'max_check', 'avg_check', 
                                                'tx_count', 'unique_brands', 'online_share', 'weekend_share', 
                                                'tx_frequency', 'recency_days'])

            print("   [FeatureEngineer] Merging User Profiles with Advanced Segments...")
            users_static = people[['user_id', 'age_bucket', 'gender_cd']].merge(
                segments[['user_id', 'segment', 'auto', 'traveler', 'vip_status']], 
                on='user_id', how='left'
            )
            users_static['loc_type'] = users_static['segment'].str.slice(0, 1).fillna('u')
            
            # 4. Собираем финальный датафрейм
            final_df = df_base[['user_id', 'offer_id']].merge(user_aggs, on=['user_id', 'offer_id'], how='left')
            final_df = final_df.merge(users_static, on='user_id', how='left')
            
            for col in ['auto', 'traveler', 'vip_status']:
                if col in final_df.columns:
                    final_df[col] = final_df[col].map(self.flag_map).fillna(0).astype('int8')
                    
            num_fill_cols = ['total_spend', 'max_check', 'tx_count', 'weekend_share', 'tx_frequency', 
                            'recency_days', 'avg_check', 'unique_brands', 'online_share']
            for col in num_fill_cols:
                if col in final_df.columns:
                    final_df[col] = final_df[col].fillna(0).astype('float32')
                    
            for col in ['age_bucket', 'gender_cd', 'segment', 'loc_type']:
                final_df[col] = final_df[col].fillna('Unknown').astype(str)

            # Очистка памяти
            del tx, df_base, user_aggs
            import gc
            gc.collect()

            return self._optimize_floats(final_df)

    def create_offer_features(self, offers, merchants, transactions=None, is_train=True):
        print(f"   [FeatureEngineer] Processing Offer Features (Train={is_train})...")
        
        df = offers.merge(
            merchants[['merchant_id_offer', 'brand_dk', 'merchant_status']], 
            on='merchant_id_offer', 
            how='left'
        )
        
        df['start_dt'] = pd.to_datetime(df['start_date'])
        df['end_dt'] = pd.to_datetime(df['end_date'])
        df['offer_duration'] = (df['end_dt'] - df['start_dt']).dt.days.fillna(0).astype('int32')
        
        if transactions is not None:
            tx = transactions[['user_id', 'brand_dk', 'event_date']].copy()
            tx['event_date'] = pd.to_datetime(tx['event_date'])
            temp_offers = df[['offer_id', 'brand_dk', 'start_dt']].copy()
            tx_brand = tx.dropna(subset=['brand_dk'])
            
            merged_tx = temp_offers.merge(tx_brand, on='brand_dk', how='inner')
            valid_tx = merged_tx[merged_tx['event_date'] < merged_tx['start_dt']]
            
            brand_pop = valid_tx.groupby('offer_id')['user_id'].nunique().reset_index()
            brand_pop.columns = ['offer_id', 'brand_global_audience']
            
            df = df.merge(brand_pop, on='offer_id', how='left')
            df['brand_global_audience'] = df['brand_global_audience'].fillna(0).astype('int32')
        else:
            df['brand_global_audience'] = 0 

        df = df.drop(columns=['start_dt', 'end_dt'])
        texts = df['offer_text'].fillna("").astype(str).values
        
        if is_train:
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, min_df=2)
            self.svd = TruncatedSVD(n_components=10, random_state=42)
            tfidf_matrix = self.tfidf.fit_transform(texts)
            embeddings = self.svd.fit_transform(tfidf_matrix)
            self._save_text_pipeline()
        else:
            if self.tfidf is None:
                self._load_text_pipeline()
            tfidf_matrix = self.tfidf.transform(texts)
            embeddings = self.svd.transform(tfidf_matrix)
            
        emb_cols = [f'txt_svd_{i}' for i in range(embeddings.shape[1])]
        emb_df = pd.DataFrame(embeddings, columns=emb_cols)
        
        final_df = pd.concat([df.reset_index(drop=True), emb_df], axis=1)
        final_df['brand_dk'] = final_df['brand_dk'].fillna(-1).astype('int32')
        final_df['merchant_status'] = final_df['merchant_status'].fillna('Unknown').astype(str)
        
        return self._optimize_floats(final_df)

    def get_user_brand_history(self, transactions, offers, merchants):
            print("   [FeatureEngineer] Building Time-Aware Client Blacklists per OFFER...")
            
            off_merch = offers[['offer_id', 'merchant_id_offer', 'start_date']].merge(
                merchants[['merchant_id_offer', 'brand_dk']], on='merchant_id_offer'
            )
            off_merch['start_date'] = pd.to_datetime(off_merch['start_date'])
            
            tx = transactions[['user_id', 'brand_dk', 'event_date']].copy()
            tx['event_date'] = pd.to_datetime(tx['event_date'])
            
            merged = off_merch.merge(tx, on='brand_dk', how='inner')
            
            past_tx = merged[merged['event_date'] < merged['start_date']]
            
            offer_users = past_tx.groupby('offer_id')['user_id'].apply(set).to_dict()
            
            os.makedirs(self.artifacts_dir, exist_ok=True)
            with open(os.path.join(self.artifacts_dir, "blacklist.pkl"), "wb") as f:
                pickle.dump(offer_users, f)
                
            return offer_users

    def _save_text_pipeline(self):
        os.makedirs(self.artifacts_dir, exist_ok=True)
        with open(os.path.join(self.artifacts_dir, "text_pipe.pkl"), "wb") as f:
            pickle.dump((self.tfidf, self.svd), f)

    def _load_text_pipeline(self):
        with open(os.path.join(self.artifacts_dir, "text_pipe.pkl"), "rb") as f:
            self.tfidf, self.svd = pickle.load(f)