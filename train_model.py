import numpy as np
import pandas as pd

from ml_pipeline.core.model_loader import (
    load_encoder,
    load_elo,
    load_team_stats,
    load_model
)

# =========================
# LOAD DATA
# =========================
def load_data():
    import os
    import pandas as pd

    BASE_DIR = os.path.dirname(os.path.dirname(__file__))

    # FORCE correct dataset file
    data_path = os.path.join(BASE_DIR, "data", "processed_matches.csv")

    df = pd.read_csv(data_path)

    print(f"Loaded RAW dataset: {len(df)} matches")

    return df


# =========================
# FEATURE ENGINEERING
# =========================
def build_features(df, encoder, elo, team_stats):

    X = []
    y = []

    for _, row in df.iterrows():

        home_team = row["home_team"]
        away_team = row["away_team"]

        # encode teams
        try:
            home_enc = float(encoder.transform([home_team])[0])
        except:
            home_enc = 0.0

        try:
            away_enc = float(encoder.transform([away_team])[0])
        except:
            away_enc = 0.0

        # elo ratings
        home_elo = elo.get(home_team, 1500)
        away_elo = elo.get(away_team, 1500)

        # attack / defense
        home_attack = team_stats.get(home_team, {}).get("attack", 0.5)
        away_attack = team_stats.get(away_team, {}).get("attack", 0.5)

        home_defense = team_stats.get(home_team, {}).get("defense", 0.5)
        away_defense = team_stats.get(away_team, {}).get("defense", 0.5)

        # forms
        home_form = row.get("home_form", 0.5)
        away_form = row.get("away_form", 0.5)

        # matchup intelligence
        home_attack_vs_away_def = home_attack - away_defense
        away_attack_vs_home_def = away_attack - home_defense

        home_def_vs_away_attack = home_defense - away_attack
        away_def_vs_home_attack = away_defense - home_attack

        # home advantage
        home_advantage = 1.15

        features = [

            home_enc,
            away_enc,

            home_elo,
            away_elo,

            home_attack,
            away_attack,

            home_defense,
            away_defense,

            home_form,
            away_form,

            home_attack_vs_away_def,
            away_attack_vs_home_def,

            home_def_vs_away_attack,
            away_def_vs_home_attack,

            home_advantage
        ]

        X.append(features)

        y.append(row["result"])

    return np.array(X), np.array(y)

# =========================
# TRAIN MODEL
# =========================
def train():

    df = load_data()

    encoder = load_encoder()
    elo = load_elo()
    team_stats = load_team_stats()

    X, y = build_features(df, encoder, elo, team_stats)

    print("Training shape:", X.shape)

    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
    model.fit(X, y)
    import joblib
    import os

    joblib.dump(model, os.path.join("ml_pipeline", "models", "football_model.pkl"))
    print("Model training complete ✔")


if __name__ == "__main__":
    train()