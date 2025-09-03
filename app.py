# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Hotel Bookings Interactive Prep", layout="wide")
sns.set(style='whitegrid')

st.title("Interactive Hotel Bookings Data Cleaning & Preprocessing")

# Load CSV locally
file_path = "hotel_bookings.csv"
df = pd.read_csv(file_path)

# ------------------------------
# Tabs
# ------------------------------
tabs = st.tabs(["Phase 1: EDA", "Phase 2: Cleaning", "Phase 3: Feature Engineering"])

# ------------------------------
# Phase 1: EDA
# ------------------------------
with tabs[0]:
    st.header("Phase 1: Exploratory Data Analysis (EDA)")
    
    if st.checkbox("Show raw data", key="eda_raw"):
        st.dataframe(df.head(20))

    st.subheader("Summary Statistics")
    st.write(df.describe())

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    missing_df = pd.DataFrame({
        "missing_count": missing,
        "missing_percent": (missing/len(df)*100).round(2)
    }).sort_values(by="missing_count", ascending=False)
    st.dataframe(missing_df[missing_df['missing_count']>0])

    # Interactive outlier visualization
    st.subheader("Interactive Outlier Visualization")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    selected_cols = st.multiselect("Select numeric columns to visualize:", numeric_cols, default=['adr', 'lead_time'])

    st.write("Adjust outlier cap threshold (values above this will be capped)")

    thresholds = {}
    for col in selected_cols:
        max_val = st.number_input(f"Max cap for {col}", min_value=0.0, value=float(df[col].max()))
        thresholds[col] = max_val

        fig, ax = plt.subplots(1,2, figsize=(12,4))
        sns.boxplot(x=df[col], ax=ax[0])
        ax[0].set_title(f'Boxplot of {col}')
        sns.histplot(df[col], bins=50, ax=ax[1])
        ax[1].set_title(f'Histogram of {col}')
        st.pyplot(fig)

# ------------------------------
# Phase 2: Data Cleaning
# ------------------------------
with tabs[1]:
    st.header("Phase 2: Data Cleaning")
    df_clean = df.copy()

    # Handle missing values
    if 'company' in df_clean.columns:
        df_clean['company'] = df_clean['company'].fillna(0).astype(int)
    if 'agent' in df_clean.columns:
        df_clean['agent'] = df_clean['agent'].fillna(0).astype(int)
    if 'country' in df_clean.columns:
        df_clean['country'] = df_clean['country'].fillna(df_clean['country'].mode()[0])
    if 'children' in df_clean.columns:
        df_clean['children'] = df_clean['children'].fillna(df_clean['children'].median())

    # Remove duplicates
    dup_before = df_clean.duplicated().sum()
    df_clean = df_clean.drop_duplicates()
    dup_after = df_clean.duplicated().sum()
    st.write(f"Removed {dup_before - dup_after} duplicate rows")

    # Apply interactive outlier capping
    for col, max_val in thresholds.items():
        df_clean.loc[df_clean[col] > max_val, col] = max_val

    st.write("Data after cleaning & outlier capping:")
    st.dataframe(df_clean.head(10))

# ------------------------------
# Phase 3: Feature Engineering & Preprocessing
# ------------------------------
with tabs[2]:
    st.header("Phase 3: Feature Engineering & Preprocessing")
    df_feat = df_clean.copy()

    # Feature Engineering
    df_feat['total_guests'] = df_feat['adults'] + df_feat['children'].fillna(0) + df_feat['babies']
    df_feat['total_nights'] = df_feat['stays_in_weekend_nights'] + df_feat['stays_in_week_nights']
    df_feat['is_family'] = np.where((df_feat['children'] + df_feat['babies']) > 0, 1, 0)

    # Plots for new features
    st.subheader("Distribution of total_guests")
    fig, ax = plt.subplots()
    sns.histplot(df_feat['total_guests'], bins=20, ax=ax)
    st.pyplot(fig)

    st.subheader("Distribution of total_nights")
    fig, ax = plt.subplots()
    sns.histplot(df_feat['total_nights'], bins=20, ax=ax)
    st.pyplot(fig)

    st.subheader("Number of family vs non-family bookings")
    fig, ax = plt.subplots()
    sns.countplot(x='is_family', data=df_feat, ax=ax)
    st.pyplot(fig)

    # Remove leakage columns
    leak_cols = ['reservation_status', 'reservation_status_date']
    for col in leak_cols:
        if col in df_feat.columns:
            df_feat.drop(col, axis=1, inplace=True)
    st.write("Removed leakage columns:", leak_cols)

    # Encoding
    low_card_cols = ['meal', 'market_segment', 'distribution_channel', 'deposit_type']
    for col in low_card_cols:
        if col in df_feat.columns:
            df_feat = pd.get_dummies(df_feat, columns=[col], prefix=[col], drop_first=True)

    if 'country' in df_feat.columns:
        freq = df_feat['country'].value_counts()/len(df_feat)
        rare_countries = freq[freq<0.01].index
        df_feat['country'] = df_feat['country'].replace(rare_countries, 'Other')
        country_freq = df_feat['country'].value_counts()/len(df_feat)
        df_feat['country_freq'] = df_feat['country'].map(country_freq)
        df_feat.drop('country', axis=1, inplace=True)

    st.write("Data after feature engineering & encoding:")
    st.dataframe(df_feat.head(10))

    # Split train/test
    target_col = 'is_canceled'  # عدّل لو اسم target مختلف
    X = df_feat.drop(target_col, axis=1)
    y = df_feat[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    st.write("Train shape:", X_train.shape)
    st.write("Test shape:", X_test.shape)

    # Save CSVs
    X_train.to_csv("X_train.csv", index=False)
    X_test.to_csv("X_test.csv", index=False)
    y_train.to_csv("y_train.csv", index=False)
    y_test.to_csv("y_test.csv", index=False)
    st.success("All datasets saved as CSV!")