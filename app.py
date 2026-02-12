import streamlit as st
import pandas as pd
import sqlite3
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Customer Churn System", layout="wide")

# ---------------- LOAD DATASET ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("Bank Customer Churn Prediction.csv")
    return df

df_raw = load_data()

# ---------------- PREPROCESS & TRAIN MODEL ----------------
@st.cache_resource
def train_model(df):
    df_model = df.copy()

    df_model["gender"] = df_model["gender"].map({"Male": 0, "Female": 1})
    df_model = pd.get_dummies(df_model, columns=["country"], drop_first=True)

    df_model = df_model.drop("customer_id", axis=1)

    X = df_model.drop("churn", axis=1)
    y = df_model["churn"]

    model = RandomForestClassifier()
    model.fit(X, y)

    return model, X.columns.tolist()

model, model_columns = train_model(df_raw)

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect("customers.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS customers(
            customer_id TEXT,
            credit_score INT,
            country TEXT,
            gender TEXT,
            age INT,
            tenure INT,
            balance REAL,
            products_number INT,
            credit_card INT,
            active_member INT,
            estimated_salary REAL,
            churn INT
        )
    """)
    conn.close()

init_db()

def add_customer(data):
    conn = sqlite3.connect("customers.db")
    conn.execute("INSERT INTO customers VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", data)
    conn.commit()
    conn.close()

def view_customers():
    conn = sqlite3.connect("customers.db")
    df = pd.read_sql("SELECT * FROM customers", conn)
    conn.close()
    return df

# ---------------- LOGIN ----------------
if "login" not in st.session_state:
    st.session_state.login = False

if not st.session_state.login:
    st.title("Customer Churn System Login")

    u = st.text_input("Username")
    p = st.text_input("Password", type="password")

    if st.button("Login"):
        if u == "admin" and p == "admin":
            st.session_state.login = True
            st.rerun()
        else:
            st.error("Wrong login")

    st.stop()

# ---------------- NAVIGATION ----------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Manage Customers", "Predict Churn", "Analytics"]
)

# ================= DASHBOARD =================
if page == "Dashboard":
    st.title("Customer Dashboard")

    df = view_customers()

    total = len(df)
    churned = df["churn"].sum() if total else 0
    active = total - churned

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Customers", total)
    c2.metric("Active Customers", active)
    c3.metric("Churn Customers", churned)

    st.subheader("Customers in Database")
    st.dataframe(df)

# ================= MANAGE CUSTOMERS =================
elif page == "Manage Customers":
    st.title("Add Customer")

    customer_id = st.text_input("Customer ID")
    credit_score = st.number_input("Credit Score", 300, 900)
    country = st.selectbox("Country", df_raw["country"].unique())
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 18, 100)
    tenure = st.number_input("Tenure", 0, 20)
    balance = st.number_input("Balance")
    products_number = st.number_input("Products", 1, 4)
    credit_card = st.selectbox("Credit Card", [1, 0])
    active_member = st.selectbox("Active Member", [1, 0])
    salary = st.number_input("Salary")

    if st.button("Save Customer"):
        add_customer((
            customer_id, credit_score, country, gender,
            age, tenure, balance, products_number,
            credit_card, active_member, salary, 0
        ))
        st.success("Customer Added!")

# ================= PREDICTION =================
elif page == "Predict Churn":
    st.title("Churn Prediction")

    credit_score = st.number_input("Credit Score", 300, 900)
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 18, 100)
    tenure = st.number_input("Tenure", 0, 20)
    balance = st.number_input("Balance")
    products_number = st.number_input("Products", 1, 4)
    credit_card = st.selectbox("Credit Card", [1, 0])
    active_member = st.selectbox("Active Member", [1, 0])
    salary = st.number_input("Salary")
    country = st.selectbox("Country", df_raw["country"].unique())

    if st.button("Predict"):

        gender_val = 1 if gender == "Female" else 0

        input_data = {
            "credit_score": credit_score,
            "gender": gender_val,
            "age": age,
            "tenure": tenure,
            "balance": balance,
            "products_number": products_number,
            "credit_card": credit_card,
            "active_member": active_member,
            "estimated_salary": salary,
        }

        for col in model_columns:
            if col.startswith("country_"):
                input_data[col] = 1 if col == f"country_{country}" else 0

        df_input = pd.DataFrame([input_data])

        for col in model_columns:
            if col not in df_input.columns:
                df_input[col] = 0

        df_input = df_input[model_columns]

        pred = model.predict(df_input)[0]
        prob = model.predict_proba(df_input)[0][1]

        if pred == 1:
            st.error(f"Customer likely to churn ({prob:.2f})")
        else:
            st.success(f"Customer likely to stay ({1-prob:.2f})")

# ================= ANALYTICS =================
elif page == "Analytics":
    st.title("Customer Analytics")

    st.subheader("Churn Distribution")
    st.bar_chart(df_raw["churn"].value_counts())

    st.subheader("Customers by Country")
    st.bar_chart(df_raw["country"].value_counts())

    st.subheader("Age Distribution")
    st.bar_chart(df_raw["age"])

    st.subheader("Balance Distribution")
    st.line_chart(df_raw["balance"])

    st.subheader("Products Usage")
    st.bar_chart(df_raw["products_number"].value_counts())
