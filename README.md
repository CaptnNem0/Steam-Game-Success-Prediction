# 🎮 Steam Game Success Prediction

A simple **Machine Learning + Streamlit** project that predicts whether a **Steam game will be successful** based on its launch and design details.

---

## 📊 Dataset Used

This project uses a **Steam Games dataset** containing information about games released on the Steam platform.

The dataset includes game metadata and review statistics.  
The target variable is derived by comparing **positive and negative reviews**.

A game is considered:
- **Successful (1)** → Positive reviews > Negative reviews  
- **Not Successful (0)** → Otherwise


The dataset (`games.csv`) is not included in the repository due to GitHub file size limits.

You can download the dataset from:
- [Kaggle / public Steam dataset source](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset)

After downloading, **rename the CSV file to `games.csv`** and place it in the **project root directory** before running the application.

---

## 🎯 Problem Statement

The goal is to predict **game success** before or at launch using only **design and launch features**, without relying on post-launch player behavior.

---

## 🧾 Dataset Description

The dataset includes the following features:

### 🎮 Game Details
- Price  
- Required Age  
- Metacritic Score  
- Genres  
- Categories  

### 💻 Platform Support
- Windows  
- Mac  
- Linux  

### 📅 Launch Information
- Release Year  

### 🏷 Target Variable
- **Success** (Binary)
  - `1` → Successful game  
  - `0` → Not successful game  

---

## 🧹 Data Preprocessing

The following steps were applied:

- Missing values removed
- Release year extracted from release date
- Removed unused or non-informative columns not required for prediction
- Categorical features encoded using **Label Encoding**
- Numerical features scaled using **StandardScaler**
- Target variable created from review counts
- Non-essential review columns removed after target creation

---

## 🧠 Machine Learning Model

- **Algorithm:** Random Forest Classifier  
- **Type:** Supervised Classification  
- **Train-Test Split:** 70% / 30%  
- **Evaluation Metric:** Accuracy  

Expected accuracy typically ranges between **60% – 80%**, depending on dataset quality.

---

## 🛠 Tools & Libraries

- Python  
- Pandas, NumPy  
- Scikit-learn  
- Streamlit  

---

## ▶️ How to Run

Make sure you have the dataset file (`games.csv`) in the project directory.

```bash
streamlit run gameprediction.py
