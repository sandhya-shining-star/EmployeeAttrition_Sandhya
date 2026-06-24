import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                             confusion_matrix, roc_curve)
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="👥", layout="wide")

st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .block-container { padding-top: 2rem; }
    h1 { color: #1a1a2e; }
    h2, h3 { color: #16213e; }
</style>
""", unsafe_allow_html=True)

st.title("👥 Employee Attrition Prediction")
st.markdown("Upload your HR dataset to explore attrition patterns and predict employee exits.")
st.divider()

with st.sidebar:
    st.header("⚙️ Settings")
    uploaded_file = st.file_uploader("Upload HR CSV File", type=["csv"])
    st.info("Upload: WA_Fn-UseC_-HR-Employee-Attrition.csv")

if uploaded_file is None:
    st.markdown("### 👈 Upload your CSV file from the sidebar to begin")
    st.stop()

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

df_raw = load_data(uploaded_file)

tabs = st.tabs(["📊 Data Overview", "🔍 EDA", "🤖 Model Training", "📈 Evaluation", "🎯 Predict Employee"])

# ── TAB 1 ─────────────────────────────────────────────────────────
with tabs[0]:
    st.header("📊 Data Overview")

    attrition_counts = df_raw['Attrition'].value_counts()
    attrition_rate = round(attrition_counts.get('Yes', 0) / len(df_raw) * 100, 2)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Employees", len(df_raw))
    col2.metric("Employees Left", int(attrition_counts.get('Yes', 0)))
    col3.metric("Employees Stayed", int(attrition_counts.get('No', 0)))
    col4.metric("Attrition Rate", f"{attrition_rate}%")

    st.markdown("---")
    st.subheader("First 10 Rows")
    st.dataframe(df_raw.head(10), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Dataset Shape")
        st.write(f"**Rows:** {df_raw.shape[0]}  |  **Columns:** {df_raw.shape[1]}")
        st.write(f"**Numeric columns:** {df_raw.select_dtypes(include='number').shape[1]}")
        st.write(f"**Categorical columns:** {df_raw.select_dtypes(include='object').shape[1]}")
    with col_b:
        st.subheader("Missing Values")
        missing = df_raw.isnull().sum()
        if missing.sum() == 0:
            st.success("✅ No missing values found!")
        else:
            st.dataframe(missing[missing > 0])

    st.info(f"⚠️ **Observation:** The dataset is imbalanced — only **{attrition_rate}%** left vs **{100-attrition_rate}%** stayed.")

# ── TAB 2 ─────────────────────────────────────────────────────────
with tabs[1]:
    st.header("🔍 Exploratory Data Analysis")

    df_eda = df_raw.copy()
    df_eda['Attrition_num'] = df_eda['Attrition'].map({'Yes': 1, 'No': 0})

    dept = df_eda.groupby('Department')['Attrition_num'].mean() * 100
    role = df_eda.groupby('JobRole')['Attrition_num'].mean() * 100

    st.subheader("Attrition Rate by Department & Job Role")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    dept.plot(kind='bar', ax=axes[0], color='#0f3460', edgecolor='white')
    axes[0].set_title('Attrition Rate by Department (%)')
    axes[0].set_ylabel('Attrition %')
    axes[0].tick_params(axis='x', rotation=15)
    role.sort_values().plot(kind='barh', ax=axes[1], color='#e94560', edgecolor='white')
    axes[1].set_title('Attrition Rate by Job Role (%)')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.subheader("Monthly Income: Left vs Stayed")
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.boxplot(x='Attrition', y='MonthlyIncome', data=df_eda,
                palette={'Yes': '#e94560', 'No': '#0f3460'}, ax=ax2)
    ax2.set_title('Monthly Income Distribution by Attrition')
    st.pyplot(fig2)
    plt.close()

    st.subheader("Work-Life Balance vs Attrition")
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    wlb = df_eda.groupby('WorkLifeBalance')['Attrition_num'].mean() * 100
    wlb.plot(kind='bar', ax=ax3, color='#533483', edgecolor='white')
    ax3.set_title('Attrition Rate by Work-Life Balance (1=Bad, 4=Best)')
    ax3.set_ylabel('Attrition %')
    ax3.tick_params(axis='x', rotation=0)
    st.pyplot(fig3)
    plt.close()

    st.subheader("Years at Company vs Attrition")
    fig4, ax4 = plt.subplots(figsize=(12, 4))
    yac = df_eda.groupby('YearsAtCompany')['Attrition_num'].mean() * 100
    yac.plot(kind='bar', ax=ax4, color='#2b9348', edgecolor='white')
    ax4.set_title('Attrition Rate by Years at Company')
    ax4.set_xlabel('Years at Company')
    ax4.set_ylabel('Attrition %')
    ax4.tick_params(axis='x', rotation=0)
    st.pyplot(fig4)
    plt.close()

    st.subheader("💡 Business Insights")
    top_role = role.idxmax()
    top_role_rate = round(role.max(), 1)
    top_dept = dept.idxmax()
    avg_income_left = round(df_eda[df_eda['Attrition'] == 'Yes']['MonthlyIncome'].mean(), 0)
    avg_income_stay = round(df_eda[df_eda['Attrition'] == 'No']['MonthlyIncome'].mean(), 0)
    st.markdown(f"""
    - 📌 **{top_role}** has the highest attrition rate at **{top_role_rate}%**
    - 🏢 **{top_dept}** department loses the most employees
    - 💰 Employees who left earned **${avg_income_left:,.0f}/month** vs **${avg_income_stay:,.0f}/month** for those who stayed
    - ⚖️ Employees with Work-Life Balance rating of **1 (Bad)** are most likely to leave
    - 📅 Attrition risk is **highest in the first 2 years** of employment
    """)

# ── TAB 3 ─────────────────────────────────────────────────────────
with tabs[2]:
    st.header("🤖 Model Training")

    @st.cache_data
    def preprocess_and_train(df):
        df2 = df.copy()
        df2.drop(columns=['EmployeeNumber', 'Over18', 'StandardHours', 'EmployeeCount'],
                 errors='ignore', inplace=True)
        df2['Attrition'] = df2['Attrition'].map({'Yes': 1, 'No': 0}).astype(int)
        df2 = pd.get_dummies(df2, drop_first=True)

        X = df2.drop('Attrition', axis=1)
        y = df2['Attrition'].astype(int)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        # KEY FIX: convert to plain numpy arrays — avoids read-only cache issue
        X_train = np.array(X_train)
        X_test  = np.array(X_test)
        y_train = np.array(y_train, dtype=int)
        y_test  = np.array(y_test,  dtype=int)

        lr = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
        rf = RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100)
        gb = GradientBoostingClassifier(random_state=42, n_estimators=100)

        lr.fit(X_train, y_train)
        rf.fit(X_train, y_train)
        gb.fit(X_train, y_train)

        return lr, rf, gb, X_train, X_test, y_train, y_test, list(X.columns), scaler

    with st.spinner("Training 3 models... Please wait ⏳"):
        lr, rf, gb, X_train, X_test, y_train, y_test, feature_names, scaler = preprocess_and_train(df_raw)

    st.success("✅ All 3 models trained successfully!")
    col1, col2, col3 = st.columns(3)
    col1.success("✅ Logistic Regression")
    col2.success("✅ Random Forest")
    col3.success("✅ Gradient Boosting")

    st.subheader("Training Configuration")
    st.table(pd.DataFrame({
        "Setting": ["Train/Test Split", "Class Imbalance Handling", "Random State", "Test Size"],
        "Value":   ["80% / 20%", "class_weight='balanced'", "42", "294 samples"]
    }))

# ── TAB 4 ─────────────────────────────────────────────────────────
with tabs[3]:
    st.header("📈 Model Evaluation")

    models_dict = {
        'Logistic Regression': lr,
        'Random Forest':       rf,
        'Gradient Boosting':   gb
    }

    # KEY FIX: always copy y_test before passing to sklearn metrics
    y_test_copy = y_test.copy()

    results = []
    for name, model in models_dict.items():
        y_pred = np.array(model.predict(X_test), dtype=int)
        y_prob = model.predict_proba(X_test)[:, 1]
        report = classification_report(y_test_copy, y_pred, output_dict=True)
        results.append({
            'Model':            name,
            'Precision (Left)': round(report['1']['precision'], 3),
            'Recall (Left)':    round(report['1']['recall'],    3),
            'F1-Score (Left)':  round(report['1']['f1-score'],  3),
            'ROC-AUC':          round(roc_auc_score(y_test_copy, y_prob), 3)
        })

    results_df = pd.DataFrame(results)
    st.subheader("Model Comparison Table")
    st.dataframe(results_df.set_index('Model'), use_container_width=True)

    best_model_name = results_df.loc[results_df['ROC-AUC'].idxmax(), 'Model']
    best_model = models_dict[best_model_name]
    st.success(f"🏆 Best Model: **{best_model_name}** — ROC-AUC = {results_df['ROC-AUC'].max()}")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Confusion Matrix")
        y_pred_best = np.array(best_model.predict(X_test), dtype=int)
        cm = confusion_matrix(y_test_copy, y_pred_best)
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Stayed', 'Left'],
                    yticklabels=['Stayed', 'Left'], ax=ax_cm)
        ax_cm.set_title(f'Confusion Matrix — {best_model_name}')
        ax_cm.set_ylabel('Actual')
        ax_cm.set_xlabel('Predicted')
        st.pyplot(fig_cm)
        plt.close()

    with col_right:
        st.subheader("ROC Curve — All 3 Models")
        fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
        colors = ['#0f3460', '#e94560', '#2b9348']
        for (name, model), color in zip(models_dict.items(), colors):
            y_prob = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test_copy, y_prob)
            auc = roc_auc_score(y_test_copy, y_prob)
            ax_roc.plot(fpr, tpr, label=f'{name} (AUC={auc:.2f})', color=color)
        ax_roc.plot([0, 1], [0, 1], 'k--')
        ax_roc.set_xlabel('False Positive Rate')
        ax_roc.set_ylabel('True Positive Rate')
        ax_roc.set_title('ROC Curve Comparison')
        ax_roc.legend(fontsize=8)
        st.pyplot(fig_roc)
        plt.close()

    st.subheader(f"🔑 Top 10 Feature Importances — {best_model_name}")
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
    else:
        importances = np.abs(best_model.coef_[0])

    feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_df = feat_df.sort_values('Importance', ascending=False).head(10)

    fig_fi, ax_fi = plt.subplots(figsize=(9, 5))
    sns.barplot(x='Importance', y='Feature', data=feat_df, palette='viridis', ax=ax_fi)
    ax_fi.set_title('Top 10 Features Driving Employee Attrition')
    plt.tight_layout()
    st.pyplot(fig_fi)
    plt.close()

    st.subheader("💼 HR Insights & Recommendations")
    top3 = feat_df['Feature'].head(3).tolist()
    st.markdown(f"""
    **Top 3 Factors:** `{top3[0]}`, `{top3[1]}`, `{top3[2]}`

    **Recommendations:**
    1. 🗓️ **30/60/90 Day Check-ins** — Most attrition happens in first 2 years. Early engagement is critical.
    2. ⏰ **Overtime Monitoring** — Flag employees on consistent overtime and offer workload relief.

    **⚠️ Limitation:** This model is trained on historical data only. Use it as a risk-flagging tool, not a final decision-maker.
    """)

# ── TAB 5 ─────────────────────────────────────────────────────────
with tabs[4]:
    st.header("🎯 Predict Attrition for a Single Employee")

    col1, col2, col3 = st.columns(3)
    with col1:
        age              = st.slider("Age", 18, 60, 30)
        monthly_income   = st.number_input("Monthly Income", 1000, 20000, 5000, step=500)
        job_satisfaction = st.selectbox("Job Satisfaction (1=Low, 4=High)", [1, 2, 3, 4], index=2)
        overtime         = st.selectbox("OverTime", ["Yes", "No"])
    with col2:
        work_life_balance        = st.selectbox("Work-Life Balance (1=Bad, 4=Best)", [1, 2, 3, 4], index=2)
        years_at_company         = st.slider("Years at Company", 0, 40, 3)
        distance_from_home       = st.slider("Distance From Home (km)", 1, 30, 5)
        environment_satisfaction = st.selectbox("Environment Satisfaction (1-4)", [1, 2, 3, 4], index=2)
    with col3:
        num_companies_worked  = st.slider("Num Companies Worked", 0, 9, 2)
        total_working_years   = st.slider("Total Working Years", 0, 40, 8)
        training_times        = st.slider("Training Times Last Year", 0, 6, 2)
        years_since_promotion = st.slider("Years Since Last Promotion", 0, 15, 1)

    if st.button("🔮 Predict Attrition Risk", use_container_width=True):
        input_row = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)

        direct_map = {
            'Age': age,
            'MonthlyIncome': monthly_income,
            'JobSatisfaction': job_satisfaction,
            'WorkLifeBalance': work_life_balance,
            'YearsAtCompany': years_at_company,
            'DistanceFromHome': distance_from_home,
            'EnvironmentSatisfaction': environment_satisfaction,
            'NumCompaniesWorked': num_companies_worked,
            'TotalWorkingYears': total_working_years,
            'TrainingTimesLastYear': training_times,
            'YearsSinceLastPromotion': years_since_promotion,
        }
        for col, val in direct_map.items():
            if col in input_row.columns:
                input_row[col] = val

        if 'OverTime_Yes' in input_row.columns:
            input_row['OverTime_Yes'] = 1 if overtime == 'Yes' else 0

        input_scaled = scaler.transform(input_row)
        prob         = best_model.predict_proba(input_scaled)[0][1]
        prediction   = int(best_model.predict(input_scaled)[0])

        st.divider()
        if prediction == 1:
            st.error("⚠️ **HIGH RISK** — This employee is likely to leave.")
        else:
            st.success("✅ **LOW RISK** — This employee is likely to stay.")

        st.metric("Attrition Probability", f"{prob * 100:.1f}%")

        color = "red" if prob > 0.5 else "green"
        st.markdown(f"""
        <div style="background:#eee;border-radius:10px;height:22px;width:100%;">
            <div style="background:{color};width:{prob*100:.0f}%;height:22px;border-radius:10px;"></div>
        </div>
        <p style="text-align:center;margin-top:6px;">Risk Level: {prob*100:.1f}%</p>
        """, unsafe_allow_html=True)