import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings("ignore")

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Pass/Fail Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.6rem; font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle { color: #6b7280; font-size: 1.05rem; margin-bottom: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc, #f1f5f9);
        border: 1px solid #e2e8f0; border-radius: 12px;
        padding: 1.2rem 1rem; text-align: center; margin-bottom: 1rem;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1e293b; }
    .metric-label { font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
    .prediction-pass {
        background: linear-gradient(135deg, #d1fae5, #a7f3d0);
        border: 2px solid #10b981; border-radius: 16px;
        padding: 1.5rem; text-align: center;
    }
    .prediction-fail {
        background: linear-gradient(135deg, #fee2e2, #fecaca);
        border: 2px solid #ef4444; border-radius: 16px;
        padding: 1.5rem; text-align: center;
    }
    .prediction-text { font-size: 2rem; font-weight: 800; }
    .section-header {
        font-size: 1.3rem; font-weight: 700; color: #1e293b;
        border-left: 4px solid #667eea; padding-left: 0.75rem;
        margin: 1.5rem 0 1rem 0;
    }
    .stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─── Load & preprocess data ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/students.csv")
    return df


@st.cache_resource
def train_model(df):
    le = LabelEncoder()
    df2 = df.copy()
    df2["parent_education"] = le.fit_transform(df2["parent_education"])

    X = df2.drop("pass", axis=1)
    y = df2["pass"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_sc, y_train)

    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, scaler.transform(X), y, cv=cv, scoring="accuracy")

    return model, scaler, le, feature_names, X_train, X_test, y_train, y_test, y_pred, y_proba, cv_scores


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Student Predictor")
    st.markdown("---")
    st.markdown("### 📋 Student Input")

    study_hours     = st.slider("📚 Study Hours / Day",      0.5, 10.0, 5.0, 0.5)
    attendance_pct  = st.slider("🏫 Attendance (%)",         40,  100,  75)
    prev_grade      = st.slider("📝 Previous Grade",          30,  100,  65)
    assignments_done= st.slider("✅ Assignments Done (0–10)", 0,   10,   7)
    sleep_hours     = st.slider("😴 Sleep Hours / Day",       4.0, 10.0, 7.0, 0.5)
    parent_edu      = st.selectbox("🎓 Parent Education",
                                   ["None", "High School", "Bachelor", "Master"])
    internet_access = st.selectbox("🌐 Internet Access", ["Yes", "No"])
    extra_classes   = st.selectbox("📖 Extra Classes",   ["Yes", "No"])

    internet_val = 1 if internet_access == "Yes" else 0
    extra_val    = 1 if extra_classes   == "Yes" else 0

    predict_btn = st.button("🔮 Predict Result", use_container_width=True, type="primary")
    st.markdown("---")
    st.markdown("*Built with Python · Sklearn · Streamlit*")


# ─── Main ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🎓 Student Pass/Fail Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Logistic Regression · Train/Test Split · Cross Validation · Accuracy</div>', unsafe_allow_html=True)

df = load_data()
model, scaler, le, feature_names, X_train, X_test, y_train, y_test, y_pred, y_proba, cv_scores = train_model(df)

acc    = accuracy_score(y_test, y_pred)
cv_mean= cv_scores.mean()
cv_std = cv_scores.std()

# ─── KPI Row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
for col, val, lbl in [
    (k1, f"{acc*100:.1f}%",          "Test Accuracy"),
    (k2, f"{cv_mean*100:.1f}%",       "CV Accuracy"),
    (k3, f"±{cv_std*100:.2f}%",       "CV Std Dev"),
    (k4, f"{len(df)}",                "Total Students"),
    (k5, f"{df['pass'].sum()}",        "Total Pass"),
]:
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{val}</div>
        <div class="metric-label">{lbl}</div>
    </div>""", unsafe_allow_html=True)


# ─── Prediction Panel ──────────────────────────────────────────────────────────
if predict_btn:
    edu_encoded = le.transform([parent_edu])[0]
    input_df = pd.DataFrame([{
        "study_hours":      study_hours,
        "attendance_pct":   attendance_pct,
        "prev_grade":       prev_grade,
        "assignments_done": assignments_done,
        "sleep_hours":      sleep_hours,
        "parent_education": edu_encoded,
        "internet_access":  internet_val,
        "extra_classes":    extra_val,
    }])

    input_sc = scaler.transform(input_df)
    pred     = model.predict(input_sc)[0]
    prob     = model.predict_proba(input_sc)[0]

    st.markdown('<div class="section-header">🔮 Prediction Result</div>', unsafe_allow_html=True)
    pc1, pc2, pc3 = st.columns([1, 1.5, 1])
    with pc2:
        if pred == 1:
            st.markdown(f"""
            <div class="prediction-pass">
                <div class="prediction-text">✅ PASS</div>
                <div style="font-size:1.1rem; color:#065f46; margin-top:0.5rem;">
                    Confidence: <strong>{prob[1]*100:.1f}%</strong>
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-fail">
                <div class="prediction-text">❌ FAIL</div>
                <div style="font-size:1.1rem; color:#7f1d1d; margin-top:0.5rem;">
                    Confidence: <strong>{prob[0]*100:.1f}%</strong>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    bar_cols = st.columns(2)
    bar_cols[0].metric("Pass Probability",  f"{prob[1]*100:.1f}%")
    bar_cols[1].metric("Fail Probability",  f"{prob[0]*100:.1f}%")
    st.progress(float(prob[1]))
    st.markdown("---")


# ─── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "📈 Model Metrics", "🔬 Feature Analysis", "🧮 Cross Validation"])

# ── Tab 1 · Dataset ──
with tab1:
    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)
    t1c1, t1c2 = st.columns([3, 1])
    with t1c1:
        st.dataframe(df.head(20), use_container_width=True, height=400)
    with t1c2:
        st.markdown("**Shape**")
        st.write(f"{df.shape[0]} rows × {df.shape[1]} cols")
        st.markdown("**Pass / Fail**")
        vc = df["pass"].value_counts()
        st.write(f"✅ Pass: {vc.get(1,0)}")
        st.write(f"❌ Fail: {vc.get(0,0)}")
        st.markdown("**Null Values**")
        st.write(df.isnull().sum().sum())

    st.markdown('<div class="section-header">📉 Feature Distributions</div>', unsafe_allow_html=True)
    num_cols = ["study_hours", "attendance_pct", "prev_grade", "assignments_done", "sleep_hours"]
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.5))
    colors = ["#667eea", "#764ba2", "#f093fb", "#4facfe", "#43e97b"]
    for ax, col, c in zip(axes, num_cols, colors):
        df[df["pass"]==1][col].hist(ax=ax, alpha=0.6, color="#10b981", bins=15, label="Pass")
        df[df["pass"]==0][col].hist(ax=ax, alpha=0.6, color="#ef4444", bins=15, label="Fail")
        ax.set_title(col.replace("_", " ").title(), fontweight="bold")
        ax.set_xlabel(""); ax.legend(fontsize=7)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Tab 2 · Model Metrics ──
with tab2:
    st.markdown('<div class="section-header">📈 Model Performance</div>', unsafe_allow_html=True)
    mc1, mc2 = st.columns(2)

    with mc1:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title("Confusion Matrix", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with mc2:
        st.markdown("**ROC Curve**")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.plot(fpr, tpr, color="#667eea", lw=2, label=f"AUC = {roc_auc:.3f}")
        ax.plot([0,1],[0,1],"k--", lw=1)
        ax.fill_between(fpr, tpr, alpha=0.1, color="#667eea")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve", fontweight="bold"); ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("**Classification Report**")
    report = classification_report(y_test, y_pred, target_names=["Fail", "Pass"], output_dict=True)
    report_df = pd.DataFrame(report).T.round(3)
    st.dataframe(report_df, use_container_width=True)


# ── Tab 3 · Feature Analysis ──
with tab3:
    st.markdown('<div class="section-header">🔬 Feature Importance (Logistic Coefficients)</div>', unsafe_allow_html=True)
    coef_df = pd.DataFrame({
        "Feature":     feature_names,
        "Coefficient": model.coef_[0]
    }).sort_values("Coefficient", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    colors_bar = ["#10b981" if c > 0 else "#ef4444" for c in coef_df["Coefficient"]]
    ax.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors_bar, edgecolor="white", height=0.6)
    ax.axvline(0, color="#1e293b", linewidth=1)
    ax.set_xlabel("Coefficient Value", fontweight="bold")
    ax.set_title("Feature Coefficients (Logistic Regression)", fontweight="bold")
    green_patch = mpatches.Patch(color="#10b981", label="Increases Pass Chance")
    red_patch   = mpatches.Patch(color="#ef4444", label="Decreases Pass Chance")
    ax.legend(handles=[green_patch, red_patch])
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown('<div class="section-header">🔗 Correlation Heatmap</div>', unsafe_allow_html=True)
    df2 = df.copy()
    df2["parent_education"] = le.transform(df2["parent_education"])
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df2.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5, annot_kws={"size": 9})
    ax.set_title("Feature Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Tab 4 · Cross Validation ──
with tab4:
    st.markdown('<div class="section-header">🧮 5-Fold Stratified Cross Validation</div>', unsafe_allow_html=True)
    cv_df = pd.DataFrame({
        "Fold":     [f"Fold {i+1}" for i in range(5)],
        "Accuracy": cv_scores,
        "Accuracy %": [f"{s*100:.2f}%" for s in cv_scores],
    })

    cc1, cc2 = st.columns([1.2, 1])
    with cc1:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bar_colors = ["#10b981" if s >= cv_mean else "#f59e0b" for s in cv_scores]
        ax.bar(cv_df["Fold"], cv_scores * 100, color=bar_colors, edgecolor="white", width=0.55)
        ax.axhline(cv_mean * 100, color="#667eea", linestyle="--", linewidth=1.5,
                   label=f"Mean = {cv_mean*100:.2f}%")
        ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105)
        ax.set_title("Cross Validation Accuracy per Fold", fontweight="bold")
        ax.legend(); plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with cc2:
        st.dataframe(cv_df[["Fold", "Accuracy %"]], use_container_width=True, hide_index=True)
        st.markdown("")
        st.metric("Mean CV Accuracy", f"{cv_mean*100:.2f}%")
        st.metric("Std Deviation",    f"±{cv_std*100:.2f}%")
        st.metric("Min Fold Score",   f"{cv_scores.min()*100:.2f}%")
        st.metric("Max Fold Score",   f"{cv_scores.max()*100:.2f}%")

    st.markdown('<div class="section-header">📊 CV Score Distribution</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 2.5))
    ax.scatter(range(1, 6), cv_scores * 100, s=120, color="#667eea", zorder=3)
    ax.plot(range(1, 6), cv_scores * 100, color="#667eea", lw=1.5)
    ax.fill_between(range(1, 6),
                    [(cv_mean - cv_std) * 100] * 5,
                    [(cv_mean + cv_std) * 100] * 5,
                    alpha=0.15, color="#667eea", label="±1 Std Dev")
    ax.axhline(cv_mean * 100, color="#f59e0b", linestyle="--", label="Mean")
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([f"Fold {i}" for i in range(1, 6)])
    ax.set_ylabel("Accuracy (%)"); ax.legend(); ax.set_title("CV Score Trend", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
