# Hotel Bookings Data Preprocessing Project

## Overview
The goal of this project is to clean and preprocess the hotel bookings dataset to prepare it for a machine learning model predicting last-minute booking cancellations.

## Project Structure

hotel_bookings_project/
│
├── hotel_bookings_preprocessing.ipynb # Jupyter Notebook with all phases
├── hotel_bookings.csv # Raw dataset
├── README.md # Project documentation
├── X_train.csv # Preprocessed training features
├── X_test.csv # Preprocessed test features
├── y_train.csv # Training target
├── y_test.csv # Test target
└── app.py # Optional Streamlit interactive app


---

## Phases

### Phase 1: EDA
- Load dataset and explore structure
- Check missing values and visualize them
- Detect outliers using boxplots and IQR

### Phase 2: Data Cleaning
- Handle missing values (company, agent, country, children)
- Remove duplicates
- Cap outliers (e.g., adr > 1000)

### Phase 3: Feature Engineering
- Create new features: `total_guests`, `total_nights`, `is_family`
- Remove data leakage columns
- Encode categorical variables (one-hot & frequency encoding)
- Split dataset into Train/Test

---

## How to Run

1. Open `hotel_bookings_preprocessing.ipynb` in Jupyter Notebook
2. Run all cells sequentially
3. Optionally, run `app.py` for an interactive Streamlit interface:
```bash
streamlit run app.py
