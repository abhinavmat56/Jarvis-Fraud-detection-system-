import numpy as np
import pandas as pd

np.random.seed(42)

N_SAMPLES = 20000
FRAUD_RATE = 0.03


def generate_dataset(n_samples=N_SAMPLES, fraud_rate=FRAUD_RATE):
    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    def make_rows(n, fraud):
        if fraud:
            transaction_amount = np.random.gamma(shape=3, scale=110, size=n)
            ratio_to_median_purchase_price = np.random.gamma(shape=3, scale=1.6, size=n)
            transaction_hour = np.random.choice(range(24), size=n, p=_hour_weights(night_heavy=True))
            day_of_week = np.random.randint(0, 7, size=n)
            repeat_retailer = np.random.choice([0, 1], size=n, p=[0.68, 0.32])
            online_order = np.random.choice([0, 1], size=n, p=[0.32, 0.68])
        else:
            transaction_amount = np.random.gamma(shape=2.2, scale=48, size=n)
            ratio_to_median_purchase_price = np.random.gamma(shape=2, scale=0.6, size=n)
            transaction_hour = np.random.choice(range(24), size=n, p=_hour_weights(night_heavy=False))
            day_of_week = np.random.randint(0, 7, size=n)
            repeat_retailer = np.random.choice([0, 1], size=n, p=[0.32, 0.68])
            online_order = np.random.choice([0, 1], size=n, p=[0.55, 0.45])

        return pd.DataFrame({
            "transaction_amount": transaction_amount,
            "transaction_hour": transaction_hour,
            "day_of_week": day_of_week,
            "ratio_to_median_purchase_price": ratio_to_median_purchase_price,
            "repeat_retailer": repeat_retailer,
            "online_order": online_order,
            "fraud": fraud,
        })

    fraud_df = make_rows(n_fraud, fraud=1)
    legit_df = make_rows(n_legit, fraud=0)
    df = pd.concat([fraud_df, legit_df], ignore_index=True)

    rng = np.random.default_rng(42)
    numeric_cols = ["transaction_amount", "ratio_to_median_purchase_price"]
    fraud_idx = df.index[df["fraud"] == 1].to_numpy()
    legit_idx = df.index[df["fraud"] == 0].to_numpy()
    n_swap = int(0.18 * len(fraud_idx))
    swap_fraud = rng.choice(fraud_idx, size=n_swap, replace=False)
    swap_legit = rng.choice(legit_idx, size=n_swap, replace=False)
    tmp = df.loc[swap_fraud, numeric_cols].to_numpy().copy()
    df.loc[swap_fraud, numeric_cols] = df.loc[swap_legit, numeric_cols].to_numpy()
    df.loc[swap_legit, numeric_cols] = tmp

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN{100000+i}" for i in range(len(df))])
    return df


def _hour_weights(night_heavy: bool):
    weights = np.ones(24)
    if night_heavy:
        for h in [0, 1, 2, 3, 4, 5, 23]:
            weights[h] = 3.5
    else:
        for h in [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:
            weights[h] = 3
    return weights / weights.sum()


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("transactions.csv", index=False)
    print(f"Generated {len(df)} rows, fraud rate {df['fraud'].mean():.2%}")
