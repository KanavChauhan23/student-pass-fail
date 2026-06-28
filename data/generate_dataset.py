import pandas as pd
import numpy as np

np.random.seed(42)
n = 500

data = {
    "study_hours": np.round(np.random.uniform(0.5, 10, n), 1),
    "attendance_pct": np.round(np.random.uniform(40, 100, n), 1),
    "prev_grade": np.round(np.random.uniform(30, 100, n), 1),
    "assignments_done": np.random.randint(0, 11, n),
    "sleep_hours": np.round(np.random.uniform(4, 10, n), 1),
    "parent_education": np.random.choice(["None", "High School", "Bachelor", "Master"], n),
    "internet_access": np.random.choice([0, 1], n, p=[0.2, 0.8]),
    "extra_classes": np.random.choice([0, 1], n, p=[0.5, 0.5]),
}

df = pd.DataFrame(data)

# Deterministic pass/fail based on weighted score
score = (
    df["study_hours"] * 0.3
    + df["attendance_pct"] * 0.25
    + df["prev_grade"] * 0.25
    + df["assignments_done"] * 0.15
    + df["extra_classes"] * 5
    - (df["sleep_hours"] < 6).astype(int) * 5
)

threshold = score.quantile(0.40)
df["pass"] = (score >= threshold).astype(int)

df.to_csv("data/students.csv", index=False)
print("Dataset saved → data/students.csv")
print(df["pass"].value_counts())
