"""
Generate a synthetic telecom customer dataset for churn prediction.

The data is SYNTHETIC (not real customers). It is generated with a fixed
random seed so anyone can reproduce the exact same dataset, and the churn
label is built from realistic business signals, e.g.:

- month-to-month contracts churn more than 1/2-year contracts
- new customers (low tenure) churn more than long-term customers
- higher monthly charges, more support tickets and low usage raise churn risk

Run:  python generate_data.py
Output: data/customers.csv
"""

import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 2000


def generate(n=N_CUSTOMERS, seed=SEED):
    rng = np.random.default_rng(seed)

    # --- Customer demographics -------------------------------------------
    gender = rng.choice(["Female", "Male"], size=n)
    senior = rng.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n, p=[0.30, 0.70])

    # --- Subscription details --------------------------------------------
    # Tenure in months: many new customers, fewer very old ones.
    tenure = np.clip(rng.gamma(shape=1.6, scale=18, size=n), 1, 72).astype(int)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20]
    )
    internet = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.35, 0.45, 0.20])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n,
        p=[0.35, 0.20, 0.22, 0.23],
    )
    paperless = rng.choice(["Yes", "No"], size=n, p=[0.60, 0.40])

    # Add-on services (only meaningful when the customer has internet).
    def addon(p_yes):
        values = rng.choice(["Yes", "No"], size=n, p=[p_yes, 1 - p_yes])
        values[internet == "No"] = "No internet"
        return values

    online_security = addon(0.35)
    tech_support = addon(0.35)
    streaming_tv = addon(0.45)

    # --- Charges and usage ------------------------------------------------
    base_charge = np.where(internet == "Fiber optic", 75,
                  np.where(internet == "DSL", 50, 22))
    addons = (
        (online_security == "Yes") * 5
        + (tech_support == "Yes") * 5
        + (streaming_tv == "Yes") * 8
    )
    monthly_charges = np.round(base_charge + addons + rng.normal(0, 6, size=n), 2)
    monthly_charges = np.clip(monthly_charges, 18, 120)
    total_charges = np.round(monthly_charges * tenure * rng.uniform(0.92, 1.0, size=n), 2)

    # Average monthly data usage in GB (0 when no internet).
    usage_gb = np.where(
        internet == "No", 0, np.clip(rng.gamma(2.2, 55, size=n), 2, 600)
    ).round(1)

    # Support tickets in the last 6 months: most customers open few.
    support_tickets = rng.poisson(lam=1.1, size=n)

    # --- Churn label -------------------------------------------------------
    # Build a churn probability from the business signals above, then sample.
    # This gives the models a real pattern to learn, with some noise.
    log_odds = (
        -1.55
        + 1.25 * (contract == "Month-to-month")
        - 0.75 * (contract == "Two year")
        - 0.035 * tenure                       # loyalty grows with tenure
        + 0.014 * (monthly_charges - 60)       # expensive plans churn more
        + 0.38 * support_tickets               # unhappy customers leave
        - 0.0018 * usage_gb                    # heavy users stay
        + 0.45 * (payment == "Electronic check")
        + 0.35 * (internet == "Fiber optic")   # pricier, more competition
        - 0.45 * (tech_support == "Yes")
        - 0.35 * (online_security == "Yes")
        + 0.30 * senior
        - 0.30 * (partner == "Yes")
        + rng.normal(0, 0.55, size=n)          # unexplained randomness
    )
    churn_prob = 1 / (1 + np.exp(-log_odds))
    churn = (rng.random(n) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:04d}" for i in range(1, n + 1)],
            "gender": gender,
            "senior_citizen": senior,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure,
            "contract": contract,
            "internet_service": internet,
            "online_security": online_security,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "payment_method": payment,
            "paperless_billing": paperless,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "usage_gb": usage_gb,
            "support_tickets": support_tickets,
            "churn": churn,
        }
    )
    return df


if __name__ == "__main__":
    data = generate()
    data.to_csv("data/customers.csv", index=False)
    print(f"Saved {len(data)} customers to data/customers.csv")
    print(f"Churn rate: {data['churn'].mean():.1%} "
          f"({data['churn'].sum()} churned / {len(data)} total)")
