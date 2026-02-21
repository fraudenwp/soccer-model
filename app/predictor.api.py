import pandas as pd
import joblib
import json
import numpy as np

class MatchPredictor:
    def __init__(self):
        """
        Uygulama başladığında modelleri ve verileri hafızaya yükler.
        """
        print("🚀 Modeller Yükleniyor...")
        self.home_goals_model = joblib.load("models2/home_goals_model_xgb.pkl")
        self.away_goals_model = joblib.load("models2/away_goals_model_xgb.pkl")
        self.meta_model = joblib.load("models2/meta_result_model_xgb.pkl")
        
        # Güncel İstatistikleri Yükle
        with open('latest_team_stats.json', 'r') as f:
            self.team_stats = json.load(f)
            
        print("✅ Sistem Hazır.")

    def get_feature_vector(self, home_id, away_id):
        """
        İki takım ID'si için modelin anlayacağı özellik vektörünü oluşturur.
        """
        h_id = str(home_id)
        a_id = str(away_id)
        
        # Takım verisi yoksa varsayılan değerler (Lige yeni çıkan takım vb.)
        if h_id not in self.team_stats or a_id not in self.team_stats:
            raise ValueError(f"Takım verisi bulunamadı: {h_id} veya {a_id}")
            
        h_stats = self.team_stats[h_id]
        a_stats = self.team_stats[a_id]
        
        # Feature Engineering (Eğitimdeki sırayla AYNI olmalı!)
        features = {
            "elo_diff": (h_stats['elo'] + 100) - a_stats['elo'], # +100 Home Adv
            "home_ppg": h_stats['ppg'],
            "away_ppg": a_stats['ppg'],
            "home_gd_per_game": h_stats['gd_per_game'],
            "away_gd_per_game": a_stats['gd_per_game'],
            "home_form_last5": h_stats['form'],
            "away_form_last5": a_stats['form']
        }
        
        return pd.DataFrame([features])

    def predict(self, home_id, away_id):
        """
        API'nin dışarıya açılan kapısı.
        """
        try:
            # 1. Temel Özellikleri Hazırla
            X_base = self.get_feature_vector(home_id, away_id)
            
            # 2. Gol Tahminleri (Katman 1)
            pred_h_goals = self.home_goals_model.predict(X_base)[0]
            pred_a_goals = self.away_goals_model.predict(X_base)[0]
            
            # Tahminleri X_base'e ekle (Meta-Model için)
            X_meta = X_base.copy()
            X_meta["pred_home_goals"] = pred_h_goals
            X_meta["pred_away_goals"] = pred_a_goals
            X_meta["pred_goal_diff"] = pred_h_goals - pred_a_goals
            
            # 3. Sonuç Tahmini (Katman 2 - Meta Agent)
            # proba: [[prob_away(0), prob_draw(1), prob_home(2)]]
            probabilities = self.meta_model.predict_proba(X_meta)[0]
            
            # 4. JSON Cevabı Oluştur
            response = {
                "match_info": {
                    "home_id": home_id,
                    "away_id": away_id
                },
                "predictions": {
                    "home_win_prob": round(float(probabilities[2]), 4),
                    "draw_prob":     round(float(probabilities[1]), 4),
                    "away_win_prob": round(float(probabilities[0]), 4),
                    "expected_goals_home": round(float(pred_h_goals), 2),
                    "expected_goals_away": round(float(pred_a_goals), 2)
                },
                "analysis": {
                    "elo_difference": round(float(X_base["elo_diff"].iloc[0]), 2),
                    "home_form": float(X_base["home_form_last5"].iloc[0]),
                    "away_form": float(X_base["away_form_last5"].iloc[0])
                }
            }
            
            return response

        except Exception as e:
            return {"error": str(e)}

# --- TEST (LOCAL) ---
if __name__ == "__main__":
    # Örnek kullanım
    engine = MatchPredictor()
    
    # ID'leri kendi verinizden bir örnekle değiştirin
    # Örn: Galatasaray (Home) vs Fenerbahçe (Away)
    sample_home_id = 2763 
    sample_away_id = 2772 
    
    result = engine.predict(sample_home_id, sample_away_id)
    print(json.dumps(result, indent=4))