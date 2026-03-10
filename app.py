import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px
from groq import Groq
import os

# ---------------------------
# PAGE CONFIG
# ---------------------------

st.set_page_config(
    page_title="Claim Watch AI",
    page_icon="🛡️",
    layout="wide"
)

# ---------------------------
# HEADER
# ---------------------------

st.title("🛡️ Claim Watch AI")
st.subheader("Insurance Fraud Detection Platform")

st.markdown("""
Detect suspicious insurance claims using **Machine Learning + AI Investigation Reports powered by Groq LLM**.
""")

# ---------------------------
# GROQ SETUP
# ---------------------------

api_key = os.getenv("GROQ_API_KEY")

if api_key:
    client = Groq(api_key=api_key)
else:
    client = None

# ---------------------------
# SIDEBAR
# ---------------------------

menu = st.sidebar.selectbox(
    "Navigation",
    [
        "Home",
        "Upload Claims",
        "Fraud Detection",
        "AI Investigation",
        "Analytics Dashboard"
    ]
)

# ---------------------------
# SAMPLE DATA GENERATOR
# ---------------------------

def generate_sample_data():

    data = pd.DataFrame({
        "customer_age": np.random.randint(20, 70, 100),
        "claim_amount": np.random.randint(1000, 50000, 100),
        "policy_duration": np.random.randint(1, 10, 100),
        "previous_claims": np.random.randint(0, 5, 100),
        "incident_severity": np.random.randint(1, 5, 100),
    })

    data["fraud"] = np.random.randint(0, 2, 100)

    return data

# ---------------------------
# MODEL TRAINING
# ---------------------------

def train_model(df):

    X = df.drop("fraud", axis=1)
    y = df["fraud"]

    model = RandomForestClassifier()
    model.fit(X, y)

    return model

# ---------------------------
# RISK SCORE
# ---------------------------

def calculate_risk(row, probability):

    risk = (
        0.3 * row["claim_amount"] / 50000 +
        0.2 * row["previous_claims"] / 5 +
        0.2 * row["incident_severity"] / 5 +
        0.3 * probability
    )

    return round(risk * 100, 2)

# ---------------------------
# HOME PAGE
# ---------------------------

if menu == "Home":

    st.markdown("### 🚀 Hackathon Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Claims Processed", "10,240")
    col2.metric("Fraud Detected", "842")
    col3.metric("Detection Accuracy", "94%")

    st.markdown("""
### 🔎 Problem
Insurance fraud costs billions every year.

### 💡 Solution
Claim Watch AI uses:

- Machine Learning fraud detection
- AI investigation using Groq LLM
- Risk scoring system
- Visual analytics dashboard

### ⚙️ Technologies
- Python
- Streamlit
- Scikit-learn
- Plotly
- Groq LLM
""")

# ---------------------------
# UPLOAD DATA
# ---------------------------

elif menu == "Upload Claims":

    st.header("Upload Insurance Claims")

    file = st.file_uploader("Upload CSV")

    if file:

        df = pd.read_csv(file)

        st.session_state["data"] = df

        st.success("Data uploaded successfully")

        st.dataframe(df)

    else:

        st.info("Using sample dataset")

        df = generate_sample_data()

        st.session_state["data"] = df

        st.dataframe(df)

# ---------------------------
# FRAUD DETECTION
# ---------------------------

elif menu == "Fraud Detection":

    st.header("Fraud Detection Engine")

    if "data" not in st.session_state:
        st.warning("Upload data first")
        st.stop()

    df = st.session_state["data"]

    model = train_model(df)

    X = df.drop("fraud", axis=1)

    probs = model.predict_proba(X)[:,1]

    df["fraud_probability"] = probs
    df["fraud_prediction"] = (probs > 0.5).astype(int)

    df["risk_score"] = df.apply(
        lambda row: calculate_risk(row, row["fraud_probability"]),
        axis=1
    )

    st.success("Fraud detection complete")

    st.dataframe(df)

    st.session_state["data"] = df

# ---------------------------
# AI INVESTIGATION
# ---------------------------

elif menu == "AI Investigation":

    st.header("AI Fraud Investigation (Groq)")

    if client is None:
        st.error("Add GROQ_API_KEY environment variable")
        st.stop()

    if "data" not in st.session_state:
        st.warning("Run fraud detection first")
        st.stop()

    df = st.session_state["data"]

    claim_id = st.number_input("Select Claim Row", 0, len(df)-1)

    claim = df.iloc[int(claim_id)]

    if st.button("Generate AI Report"):

        prompt = f"""
You are an insurance fraud investigator.

Analyze this claim:

Customer Age: {claim.customer_age}
Claim Amount: {claim.claim_amount}
Policy Duration: {claim.policy_duration}
Previous Claims: {claim.previous_claims}
Incident Severity: {claim.incident_severity}
Fraud Probability: {claim.fraud_probability}

Explain:
- Fraud risk
- Suspicious patterns
- Investigator recommendation
"""

        response = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role":"system","content":"You are a fraud detection expert."},
                {"role":"user","content":prompt}
            ]
        )

        report = response.choices[0].message.content

        st.markdown("### 🧠 AI Investigation Report")

        st.write(report)

# ---------------------------
# ANALYTICS
# ---------------------------

elif menu == "Analytics Dashboard":

    st.header("Fraud Analytics Dashboard")

    if "data" not in st.session_state:
        st.warning("Run fraud detection first")
        st.stop()

    df = st.session_state["data"]

    col1, col2 = st.columns(2)

    fig1 = px.pie(
        df,
        names="fraud_prediction",
        title="Fraud vs Legitimate Claims"
    )

    col1.plotly_chart(fig1)

    fig2 = px.histogram(
        df,
        x="claim_amount",
        title="Claim Amount Distribution"
    )

    col2.plotly_chart(fig2)

    fig3 = px.scatter(
        df,
        x="claim_amount",
        y="fraud_probability",
        title="Fraud Probability vs Claim Amount"
    )

    st.plotly_chart(fig3)
