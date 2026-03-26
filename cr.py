import pandas as pd
import numpy as np

class CandidateRetriever:
    def __init__(self, transactions, people, user_embs=None, brand_embs=None, offers_df=None, merchants_df=None):
        print("   [Retriever] Indexing user activity and embeddings...")
        self.tx_dates = transactions[['user_id', 'event_date']].copy()
        self.tx_dates['event_date'] = pd.to_datetime(self.tx_dates['event_date'])

        self.user_embs = user_embs
        self.brand_embs = brand_embs
        
        if offers_df is not None and merchants_df is not None:
            self.offer_to_brand = offers_df[['offer_id', 'merchant_id_offer']].merge(
                merchants_df[['merchant_id_offer', 'brand_dk']], on='merchant_id_offer'
            ).set_index('offer_id')['brand_dk'].to_dict()
        else:
            self.offer_to_brand = {}

        if self.user_embs is not None:
            svd_cols = [c for c in self.user_embs.columns if str(c).startswith('u_svd_')]
            self.u_ids = self.user_embs['user_id'].values
            u_mat = self.user_embs[svd_cols].values
            
            u_norms = np.linalg.norm(u_mat, axis=1, keepdims=True)
            u_norms[u_norms == 0] = 1e-10
            self.u_mat_norm = u_mat / u_norms
            
            self.uid_to_idx = {uid: i for i, uid in enumerate(self.u_ids)}
            
        if self.brand_embs is not None:
            b_svd_cols = [c for c in self.brand_embs.columns if str(c).startswith('b_svd_')]
            self.b_ids = self.brand_embs['brand_dk'].values
            b_mat = self.brand_embs[b_svd_cols].values
            
            b_norms = np.linalg.norm(b_mat, axis=1, keepdims=True)
            b_norms[b_norms == 0] = 1e-10
            self.b_mat_norm = b_mat / b_norms
            
            self.bid_to_idx = {bid: i for i, bid in enumerate(self.b_ids)}

    def get_candidates(self, offer_id, offer_start_date, blacklist, top_k=30000):
        offer_start = pd.to_datetime(offer_start_date)
        
        mask = self.tx_dates['event_date'] < offer_start
        active_users = self.tx_dates[mask]['user_id'].unique()
        
        b_list = blacklist.get(offer_id, set())
        valid_candidates = list(set(active_users) - b_list)
        
        if len(valid_candidates) <= top_k:
            return valid_candidates

        candidates_set = set()
        
        if self.user_embs is not None and self.brand_embs is not None:
            brand_dk = self.offer_to_brand.get(offer_id)
            if brand_dk in self.bid_to_idx:
                b_idx = self.bid_to_idx[brand_dk]
                b_vec = self.b_mat_norm[b_idx]
                
                valid_idxs = [self.uid_to_idx[u] for u in valid_candidates if u in self.uid_to_idx]
                if len(valid_idxs) > 0:
                    sub_mat = self.u_mat_norm[valid_idxs]
                    scores = sub_mat.dot(b_vec)
                    
                    if len(valid_idxs) > top_k:
                        top_k_local_idxs = np.argpartition(scores, -top_k)[-top_k:]
                    else:
                        top_k_local_idxs = np.argsort(-scores)
                        
                    svd_candidates = [self.u_ids[valid_idxs[i]] for i in top_k_local_idxs]
                    candidates_set.update(svd_candidates)

        remaining_k = top_k - len(candidates_set)
        if remaining_k > 0:
            past_tx = self.tx_dates[self.tx_dates['event_date'] < offer_start]
            tx_counts = past_tx.groupby('user_id').size().to_dict()
            
            remaining_pool = [u for u in valid_candidates if u not in candidates_set]
            sorted_by_activity = sorted(remaining_pool, key=lambda x: tx_counts.get(x, 0), reverse=True)
            
            candidates_set.update(sorted_by_activity[:remaining_k])

        return list(candidates_set)