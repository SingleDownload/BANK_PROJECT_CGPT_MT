
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

st.set_page_config(layout="wide")

st.title("🏦 Universal Bank - Personal Loan Prediction Dashboard")

# Load data
df = pd.read_csv("UniversalBank.csv")

st.subheader("📊 Dataset Overview")
st.write(df.head())

st.markdown("This dataset contains customer demographics, financial behavior, and past campaign response.")

# Drop ID
df_model = df.drop(columns=["ID", "ZIP Code"], errors='ignore')

X = df_model.drop("Personal Loan", axis=1)
y = df_model["Personal Loan"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Models
models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

results = []
roc_data = {}

st.subheader("📈 Model Performance")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append([name, acc, prec, rec, f1])

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    roc_data[name] = (fpr, tpr, roc_auc)

results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"])
st.dataframe(results_df)

st.markdown("Comparison of models based on classification metrics.")

# ROC Curve
st.subheader("📉 ROC Curve")
fig, ax = plt.subplots()

for name, (fpr, tpr, roc_auc) in roc_data.items():
    ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

ax.plot([0,1], [0,1], linestyle='--')
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend()

st.pyplot(fig)

# Confusion Matrix (Random Forest)
st.subheader("📊 Confusion Matrix (Random Forest)")
rf = models["Random Forest"]
y_pred_rf = rf.predict(X_test)

cm = confusion_matrix(y_test, y_pred_rf)
cm_percent = cm / cm.sum()

fig2, ax2 = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", ax=ax2)
ax2.set_title("Confusion Matrix (Counts)")

st.pyplot(fig2)

# Upload prediction
st.subheader("📂 Upload Test Data for Prediction")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    test_data = pd.read_csv(uploaded_file)
    preds = rf.predict(test_data)
    test_data["Predicted Personal Loan"] = preds

    st.write(test_data.head())

    csv = test_data.to_csv(index=False).encode('utf-8')
    st.download_button("Download Predictions", csv, "predictions.csv", "text/csv")
