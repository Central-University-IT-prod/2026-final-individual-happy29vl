import pandas as pd
import numpy as np
import gc

class DatasetBuilder:
    def __init__(self, feature_engineer):
        self.fe = feature_engineer

    def create_train_samples(self, transactions, offers_list, offers_df, merchants_df, seens_df=None, neg_ratio=3.0):
        print("   [DatasetBuilder] Collecting True Positives (Leakage-Free Ground Truth)...")

        off_merch = offers_df[offers_df['offer_id'].isin(offers_list)][['offer_id', 'merchant_id_offer', 'start_date', 'end_date']]
        off_merch = off_merch.merge(merchants_df[['merchant_id_offer', 'brand_dk']], on='merchant_id_offer')
        off_merch['start_date'] = pd.to_datetime(off_merch['start_date'])
        off_merch['end_date'] = pd.to_datetime(off_merch['end_date'])

        tx = transactions[['user_id', 'brand_dk', 'event_date']].copy()
        tx['event_date'] = pd.to_datetime(tx['event_date'])
        
        merged = tx.merge(off_merch, on='brand_dk', how='inner')
        
        pos_mask = (merged['event_date'] >= merged['start_date']) & (merged['event_date'] <= merged['end_date'])
        all_pos = merged[pos_mask][['user_id', 'offer_id']].drop_duplicates()
        
        del merged, tx, off_merch
        gc.collect()

        print(f"   [DatasetBuilder] Found {len(all_pos)} true positive interactions.")

        offer_dates = offers_df.set_index('offer_id')['start_date'].apply(pd.to_datetime).to_dict()
        
        print("   [DatasetBuilder] Calculating user first transaction dates...")
        tx_dates = transactions[['user_id', 'event_date']].copy()
        tx_dates['event_date'] = pd.to_datetime(tx_dates['event_date'])
        user_first_tx_df = tx_dates.groupby('user_id')['event_date'].min().reset_index()
            
        final_samples_list = []
        np.random.seed(42)
        
        pos_grouped = all_pos.groupby('offer_id')
        print(f"   [DatasetBuilder] Processing {len(pos_grouped)} offers for negative sampling...")
        
        for offer_id, group in pos_grouped:
            if offer_id not in offer_dates:
                continue
                
            offer_start = offer_dates[offer_id]
            
            valid_uids_series = user_first_tx_df[user_first_tx_df['event_date'] < offer_start]['user_id']
            valid_pool_set = set(valid_uids_series)
            
            if not valid_pool_set:
                continue
            
            true_pos_users = set(group['user_id']) & valid_pool_set
            if not true_pos_users:
                continue
                
            offer_pos = pd.DataFrame({'user_id': list(true_pos_users), 'offer_id': offer_id})
            offer_pos['target'] = 1
            
            target_neg_count = int(len(true_pos_users) * neg_ratio)
            
            seens_users = set()
            if seens_df is not None:
                seens_users = set(seens_df[seens_df['offer_id'] == offer_id]['user_id'])
            
            hard_negs_pool = list((seens_users & valid_pool_set) - true_pos_users)
            easy_negs_pool = list(valid_pool_set - true_pos_users - set(hard_negs_pool))
            
            # Учим отличать таргет в массе шума (20% хард-негативов, 80% изи-негативов)
            target_hard_ratio = 0.20
            num_hard = int(target_neg_count * target_hard_ratio)
            num_hard = min(num_hard, len(hard_negs_pool))
            
            num_easy = target_neg_count - num_hard
            num_easy = min(num_easy, len(easy_negs_pool))
            
            final_neg_users = []
            if num_hard > 0:
                final_neg_users.extend(np.random.choice(hard_negs_pool, size=num_hard, replace=False))
            if num_easy > 0:
                final_neg_users.extend(np.random.choice(easy_negs_pool, size=num_easy, replace=False))
                
            if final_neg_users:
                offer_neg = pd.DataFrame({'user_id': final_neg_users, 'offer_id': offer_id})
                offer_neg['target'] = 0
                final_samples_list.append(offer_pos)
                final_samples_list.append(offer_neg)
            
        if final_samples_list:
            train_samples = pd.concat(final_samples_list, ignore_index=True)
        else:
            return pd.DataFrame(columns=['user_id', 'offer_id', 'target'])
            
        print(f"   -> Final dataset size: {len(train_samples)} (Pos: {train_samples['target'].sum()})")
        return train_samples.sample(frac=1, random_state=42).reset_index(drop=True)

    def clean_invalid_users(self, samples_df, blacklist_dict, merchants_df, offers_df):
        print("   [DatasetBuilder] Filtering out existing clients (Blacklist)...")
        keep_mask = [
            uid not in blacklist_dict.get(oid, set()) 
            for uid, oid in zip(samples_df['user_id'], samples_df['offer_id'])
        ]
        filtered_df = samples_df[keep_mask].copy()
        print(f"   -> Removed {len(samples_df) - len(filtered_df)} pairs.")
        return filtered_df

    def merge_features(self, samples_df, user_features_df, offer_features_df):
        print("   [DatasetBuilder] Merging all features (Clean PiT)...")
        df = samples_df.merge(user_features_df, on=['user_id', 'offer_id'], how='inner')
        df = df.merge(offer_features_df, on='offer_id', how='left')
        
        u_svd_cols = [c for c in df.columns if str(c).startswith('u_svd_')]
        b_svd_cols = [c for c in df.columns if str(c).startswith('b_svd_')]
        
        if u_svd_cols and b_svd_cols and len(u_svd_cols) == len(b_svd_cols):
            df[u_svd_cols] = df[u_svd_cols].fillna(0)
            df[b_svd_cols] = df[b_svd_cols].fillna(0)
            
            u_mat = df[u_svd_cols].values
            b_mat = df[b_svd_cols].values
            
            df['svd_dot_product'] = (u_mat * b_mat).sum(axis=1)
            
            u_norm = np.linalg.norm(u_mat, axis=1)
            b_norm = np.linalg.norm(b_mat, axis=1)
            denom = u_norm * b_norm
            denom[denom == 0] = 1e-10 
            df['svd_cosine_sim'] = df['svd_dot_product'] / denom
        
        if 'segment' in df.columns and 'brand_dk' in df.columns:
            df['segment_brand_cross'] = df['segment'].astype(str) + "_" + df['brand_dk'].astype(str)

        known_cat_cols = ['segment', 'gender_cd', 'age_bucket', 'merchant_status', 'loc_type', 'brand_dk', 'segment_brand_cross']
        cat_cols = [c for c in df.columns if c in known_cat_cols or df[c].dtype == 'object']
        
        for col in cat_cols:
            df[col] = df[col].fillna("Unknown").astype(str)
            
        num_cols = [c for c in df.columns if c not in cat_cols and c != 'target']
        df[num_cols] = df[num_cols].fillna(0).astype('float32')
        
        return df