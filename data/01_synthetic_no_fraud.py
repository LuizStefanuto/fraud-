from datetime import datetime, timedelta
from pathlib import Path
import random

from faker import Faker
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT_DIR / "sportsbook_transactions_clean.csv"
N = 100_000
NUM_USERS = 5_000
SHARED_DEVICE_COUNT = 50


def main():
    fake = Faker()
    Faker.seed(42)
    np.random.seed(42)
    random.seed(42)

    user_ids = np.random.randint(1, NUM_USERS + 1, size=N)

    shared_devices = [f"shared_device_{i}" for i in range(SHARED_DEVICE_COUNT)]
    shared_device_ips = {device: fake.ipv4() for device in shared_devices}

    device_ids = []
    ip_addresses = []

    for user_id in user_ids:
        if np.random.rand() < 0.95:
            device = f"device_{user_id}"
            ip = fake.ipv4()
        else:
            device = random.choice(shared_devices)
            ip = shared_device_ips[device]

        device_ids.append(device)
        ip_addresses.append(ip)

    hour_probs = np.array(
        [
            0.01,
            0.01,
            0.01,
            0.01,
            0.02,
            0.02,
            0.03,
            0.04,
            0.05,
            0.05,
            0.05,
            0.05,
            0.05,
            0.05,
            0.05,
            0.06,
            0.07,
            0.08,
            0.09,
            0.09,
            0.08,
            0.06,
            0.04,
            0.02,
        ]
    )
    hour_probs = hour_probs / hour_probs.sum()
    weighted_hours = np.random.choice(range(24), size=N, p=hour_probs)

    timestamps = []
    for hour in weighted_hours:
        random_days = random.randint(0, 365)
        base_date = datetime.now() - timedelta(days=random_days)
        timestamps.append(
            base_date.replace(
                hour=int(hour),
                minute=random.randint(0, 59),
                second=random.randint(0, 59),
                microsecond=0,
            )
        )

    df = pd.DataFrame(
        {
            "user_id": user_ids,
            "timestamp": timestamps,
            "ip_address": ip_addresses,
            "device_id": device_ids,
            "minutes_since_signup": np.random.exponential(scale=5000, size=N),
            "deposit_amount": np.random.lognormal(mean=3, sigma=1, size=N),
            "stake": np.random.lognormal(mean=2, sigma=0.7, size=N),
            "odds": np.random.uniform(1.1, 5.0, size=N),
            "won_bet": np.random.choice([0, 1], size=N, p=[0.55, 0.45]),
            "withdrawal_amount": np.where(
                np.random.rand(N) < 0.15,
                np.random.lognormal(3, 1, N),
                0,
            ),
        }
    )

    print(df.head())
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nDataset saved to {OUTPUT_PATH.name}.")


if __name__ == "__main__":
    main()
