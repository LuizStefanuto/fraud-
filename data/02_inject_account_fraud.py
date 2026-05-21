from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT_DIR / "sportsbook_transactions_clean.csv"
OUTPUT_PATH = ROOT_DIR / "sportsbook_transactions_with_fraud.csv"
FRAUD_USER_RATE = 0.02
RING_SHARE = 0.80
RING_COUNT = 5


def main():
    np.random.seed(42)

    df = pd.read_csv(INPUT_PATH)
    df["fraud"] = 0
    df["fraud_type"] = "none"

    unique_users = df["user_id"].unique()
    num_fraud_users = int(len(unique_users) * FRAUD_USER_RATE)
    fraud_users = np.random.choice(unique_users, size=num_fraud_users, replace=False)

    ring_size = int(num_fraud_users * RING_SHARE)
    ring_users = fraud_users[:ring_size]
    solo_users = fraud_users[ring_size:]

    df.loc[df["user_id"].isin(fraud_users), "fraud"] = 1
    df.loc[df["user_id"].isin(ring_users), "fraud_type"] = "ring"
    df.loc[df["user_id"].isin(solo_users), "fraud_type"] = "solo"

    ring_groups = np.array_split(ring_users, RING_COUNT)

    for ring_id, users_in_ring in enumerate(ring_groups):
        idx = df[df["user_id"].isin(users_in_ring)].index

        ring_devices = [f"ring_{ring_id}_device_{i}" for i in range(3)]
        ring_ips = [f"10.{ring_id}.0.{i}" for i in range(1, 6)]

        df.loc[idx, "device_id"] = np.random.choice(ring_devices, size=len(idx))
        df.loc[idx, "ip_address"] = np.random.choice(ring_ips, size=len(idx))
        df.loc[idx, "minutes_since_signup"] = np.random.uniform(1, 30, size=len(idx))

        ring_deposits = np.random.normal(loc=80, scale=15, size=len(idx))
        df.loc[idx, "deposit_amount"] = np.clip(ring_deposits, 5, None)

        ring_stakes = np.random.normal(loc=25, scale=8, size=len(idx))
        df.loc[idx, "stake"] = np.clip(ring_stakes, 2, None)

        df.loc[idx, "odds"] = np.random.uniform(1.1, 1.3, size=len(idx))
        df.loc[idx, "withdrawal_amount"] = np.random.lognormal(mean=5, sigma=0.5, size=len(idx))
        df.loc[idx, "won_bet"] = np.random.choice([0, 1], size=len(idx), p=[0.2, 0.8])

    solo_idx = df[df["user_id"].isin(solo_users)].index
    df.loc[solo_idx, "minutes_since_signup"] = np.random.uniform(1, 20, size=len(solo_idx))
    df.loc[solo_idx, "deposit_amount"] = np.random.lognormal(mean=3.8, sigma=0.5, size=len(solo_idx))
    df.loc[solo_idx, "stake"] = np.random.lognormal(mean=3.2, sigma=0.6, size=len(solo_idx))
    df.loc[solo_idx, "withdrawal_amount"] = np.random.lognormal(mean=5, sigma=0.7, size=len(solo_idx))
    df.loc[solo_idx, "odds"] = np.random.uniform(1.1, 1.25, size=len(solo_idx))
    df.loc[solo_idx, "won_bet"] = np.random.choice([0, 1], size=len(solo_idx), p=[0.15, 0.85])

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Fraud injected and dataset saved to {OUTPUT_PATH.name}.")


if __name__ == "__main__":
    main()
