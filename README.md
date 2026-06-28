# 🎓 Student Pass/Fail Predictor

A Machine Learning web app built with **Python, Pandas, Logistic Regression, Train/Test Split, Accuracy & Cross Validation** — deployed on Streamlit Cloud.

---

## 📁 Project Structure

```
student_pass_fail/
├── app.py                  ← Main Streamlit app
├── requirements.txt        ← Python dependencies
├── .streamlit/
│   └── config.toml         ← Theme & server config
└── data/
    ├── students.csv         ← Dataset (500 students)
    └── generate_dataset.py  ← Script to regenerate data
```

---

## 🧠 Skills Used

| Skill | Usage |
|---|---|
| Python | Core language |
| Pandas | Data loading, manipulation |
| Logistic Regression | Classification model |
| Train/Test Split | 80/20 stratified split |
| Accuracy | Test set accuracy metric |
| Cross Validation | 5-Fold Stratified CV |

---

## 🚀 Deploy to Streamlit Cloud (Step-by-Step)

### Step 1 — Push to GitHub

```bash
# Initialize repo
cd student_pass_fail
git init
git add .
git commit -m "Initial commit: Student Pass/Fail Predictor"

# Push to GitHub (create repo on github.com first)
git remote add origin https://github.com/YOUR_USERNAME/student-pass-fail.git
git branch -M main
git push -u origin main
```

### Step 2 — Deploy on Streamlit Cloud

1. Go to **[share.streamlit.io](https://share.streamlit.io)**
2. Sign in with GitHub
3. Click **"New app"**
4. Fill in:
   - **Repository:** `YOUR_USERNAME/student-pass-fail`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **"Deploy!"**

✅ Your app will be live at:
`https://YOUR_USERNAME-student-pass-fail-app-XXXX.streamlit.app`

---

## 🏃 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🎯 Features

- **Sidebar Predictor** — Adjust student inputs and get instant Pass/Fail prediction with confidence %
- **Dataset Tab** — View data, pass/fail split, feature distributions
- **Model Metrics Tab** — Confusion Matrix, ROC Curve, Classification Report
- **Feature Analysis Tab** — Logistic Coefficients, Correlation Heatmap
- **Cross Validation Tab** — 5-Fold CV scores, mean, std dev, trend chart
