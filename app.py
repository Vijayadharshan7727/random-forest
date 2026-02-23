# ==========================================
# House Price Prediction App
# Random Forest Regression - Streamlit
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction App")
st.markdown("### Predict California House Prices using Random Forest Regression")

# ---------------- LOAD DATA ---------------- #
@st.cache_data
def load_data():
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df["HousePrice"] = housing.target
    return df

df = load_data()

X = df.drop("HousePrice", axis=1)
y = df["HousePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

# ---------------- SIDEBAR INPUT ---------------- #
st.sidebar.header("📊 Enter Property Details")

MedInc = st.sidebar.slider("Median Income", 0.0, 15.0, 5.0)
HouseAge = st.sidebar.slider("House Age", 1, 50, 20)
AveRooms = st.sidebar.slider("Average Rooms", 1.0, 15.0, 5.0)
AveBedrms = st.sidebar.slider("Average Bedrooms", 0.5, 5.0, 1.0)
Population = st.sidebar.slider("Population", 100, 5000, 1000)
AveOccup = st.sidebar.slider("Average Occupancy", 1.0, 10.0, 3.0)
Latitude = st.sidebar.slider("Latitude", 32.0, 42.0, 34.0)
Longitude = st.sidebar.slider("Longitude", -124.0, -114.0, -118.0)

input_data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                        Population, AveOccup, Latitude, Longitude]])

prediction = model.predict(input_data)

# ---------------- DISPLAY SECTION ---------------- #
col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Model Performance")
    st.metric("R² Score", f"{r2:.2f}")
    st.metric("Mean Absolute Error", f"{mae:.2f}")

with col2:
    st.subheader("💰 Predicted House Price")
    st.success(f"${prediction[0]*100000:,.2f}")

# ---------------- FEATURE IMPORTANCE ---------------- #
st.subheader("🌳 Feature Importance")

importances = model.feature_importances_
feature_names = X.columns

fig, ax = plt.subplots()
ax.barh(feature_names, importances)
ax.set_xlabel("Importance")
ax.set_title("Random Forest Feature Importance")
st.pyplot(fig)

st.markdown("---")
st.markdown("Built with ❤️ using Streamlit & Random Forest")