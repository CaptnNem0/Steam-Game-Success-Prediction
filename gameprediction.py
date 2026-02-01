import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ===========================
# PAGE CONFIG
# ===========================
st.set_page_config(
    page_title="🎮 Steam Game Success Predictor",
    page_icon="🎮",
    layout="wide"
)

# ===========================
# CUSTOM CSS
# ===========================
st.markdown("""
    <style>
    /* Background Gradient */
    .stApp {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: #ffffff;
    }
    /* Title style */
    h1 {
        color: #00ffff;
        text-align: center;
        font-family: 'Courier New', Courier, monospace;
    }
    /* Section headers */
    h2, h3 {
        color: #ffcc00;
        font-family: 'Courier New', Courier, monospace;
    }
    /* Buttons */
    div.stButton > button {
        background-color: #00ffff;
        color: black;
        font-weight: bold;
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }
    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00ffdd, #00ffff);
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1>🎮 Steam Game Success Predictor</h1>", unsafe_allow_html=True)
st.write("Predict if a game is likely to succeed based on **launch & design features**.")

# ===========================
# LOAD DATA
# ===========================
@st.cache_data
def load_data(csv_path="games.csv"):
    df = pd.read_csv(csv_path)

    if "release_year" not in df.columns:
        if "Release date" in df.columns:
            df["Release date"] = pd.to_datetime(df["Release date"], errors="coerce")
            df["release_year"] = df["Release date"].dt.year.fillna(2023).astype(int)
        else:
            st.error("❌ Dataset missing 'release_year' and 'Release date'.")
            st.stop()

    keep_cols = ["Price","Required age","Metacritic score","Genres","Categories","Windows","Mac","Linux","release_year"]
    target_cols = ["Positive","Negative"]

    missing = [c for c in keep_cols+target_cols if c not in df.columns]
    if missing:
        st.error(f"❌ Missing required columns: {missing}")
        st.stop()

    df = df[keep_cols+target_cols]
    df.dropna(inplace=True)
    df["Success"] = (df["Positive"] > df["Negative"]).astype(int)
    df.drop(columns=["Positive","Negative"], inplace=True)

    # Fill text & boolean
    for col in ["Genres","Categories"]:
        df[col] = df[col].fillna("Unknown").astype(str)
    for col in ["Windows","Mac","Linux"]:
        df[col] = df[col].fillna(0).astype(int)

    return df

# ===========================
# TRAIN MODEL
# ===========================
@st.cache_resource
def train_model(df):
    df = df.copy()
    encoders = {}
    for col in ["Genres","Categories"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df.drop("Success", axis=1)
    y = df["Success"]

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=42)

    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, scaler, encoders, numeric_cols, acc

# ===========================
# LOAD & TRAIN
# ===========================
df = load_data()
if df.shape[0]<50:
    st.error("❌ Not enough valid rows after preprocessing.")
    st.stop()

model, scaler, encoders, numeric_cols, acc = train_model(df)
st.success(f"✅ Model Accuracy: **{acc*100:.2f}%**")

# ===========================
# USER INPUT FORM
# ===========================
st.markdown("<h2>🧾 Enter Game Details</h2>", unsafe_allow_html=True)
with st.form("game_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        price = st.slider("💰 Price (₹)",0,5000,500,step=10)
    with col2:
        age = st.selectbox("🔞 Required Age",[0,7,12,16,18])
    with col3:
        meta = st.slider("📝 Metacritic Score",0,100,70)

    genres = st.selectbox("🎭 Genre",encoders["Genres"].classes_)
    categories = st.selectbox("📂 Category",encoders["Categories"].classes_)

    st.markdown("💻 Supported Platforms")
    col1, col2, col3 = st.columns(3)
    with col1:
        win = st.checkbox("Windows",value=True)
    with col2:
        mac = st.checkbox("Mac")
    with col3:
        linux = st.checkbox("Linux")

    year = st.slider("📅 Release Year",2005,2026,2024)

    submitted = st.form_submit_button("🚀 Predict Success")

# ===========================
# PREDICTION
# ===========================
if submitted:
    genre_enc = encoders["Genres"].transform([genres])[0]
    category_enc = encoders["Categories"].transform([categories])[0]

    input_df = pd.DataFrame([{
        "Price":price,
        "Required age":age,
        "Metacritic score":meta,
        "Genres":genre_enc,
        "Categories":category_enc,
        "Windows":int(win),
        "Mac":int(mac),
        "Linux":int(linux),
        "release_year":year
    }])
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    # --- DISPLAY RESULT ---
    st.markdown("---")
    st.markdown("<h2>📊 Prediction Result</h2>", unsafe_allow_html=True)
    if pred==1:
        st.success(f"✅ Likely SUCCESSFUL ({prob*100:.1f}%)")
        st.progress(int(prob*100))
    else:
        st.error(f"⚠️ Likely NOT successful ({prob*100:.1f}%)")
        st.progress(int(prob*100))

    with st.expander("ℹ️ Prediction Info"):
        st.write("""
        - Model uses only **design & launch features**, not reviews or player data.
        - Accuracy depends on dataset quality (~60-80% expected).
        - Features: Price, Age, Metacritic, Genre, Category, OS, Release Year.
        """)

import time

if submitted:
    genre_enc = encoders["Genres"].transform([genres])[0]
    category_enc = encoders["Categories"].transform([categories])[0]

    input_df = pd.DataFrame([{
        "Price":price,
        "Required age":age,
        "Metacritic score":meta,
        "Genres":genre_enc,
        "Categories":category_enc,
        "Windows":int(win),
        "Mac":int(mac),
        "Linux":int(linux),
        "release_year":year
    }])
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    # --- Animated probability ---
    st.markdown("---")
    st.markdown("<h2>📊 Prediction Result</h2>", unsafe_allow_html=True)

    progress_bar = st.progress(0)
    text_placeholder = st.empty()
    
    for i in range(int(prob*100)+1):
        progress_bar.progress(i)
        text_placeholder.markdown(f"⏳ Calculating... {i}%")
        time.sleep(0.02)  # controls speed of animation

    # --- Display final result ---
    if pred == 1:
        text_placeholder.markdown(f"✅ Likely SUCCESSFUL ({prob*100:.1f}%)")
        st.balloons()  # 🎉 success animation
    else:
        text_placeholder.markdown(f"⚠️ Likely NOT successful ({prob*100:.1f}%)")
        st.error("Better luck next time!") 
