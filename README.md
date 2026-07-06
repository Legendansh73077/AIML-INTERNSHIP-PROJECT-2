# 🏠 House Rent Prediction System

A production-ready, interactive Machine Learning web application designed to estimate and evaluate rental real estate properties in major Indian metropolitan cities. Built on a Gradient Boosting pipeline and served with a custom-styled Streamlit interface featuring dynamic visualizations, prediction log histories, and bulk prediction options.

---

## 🚀 Features

- **🔮 Single Valuation Calculator:** Input property parameters (BHK, size, location, furnishing, floors, etc.) to receive instant monthly rent estimates with upper/lower bounds.
- **📁 Bulk Prediction Pipeline:** Upload bulk portfolios in CSV format to predict rents for multiple properties concurrently, preview the results in-app, and download the annotated dataset.
- **📊 Dataset Explorer:** Dynamically filter and browse the historical database records, examine data statistics, and download raw CSV data.
- **📈 Interactive EDA Charts:** Explore market insights via Plotly visualizations, including size vs. price trendlines, city boxplots, BHK segment comparisons, and correlation matrices.
- **🏆 Model Performance Audit:** Compare R², MAE, and RMSE coefficients of multiple models (Linear Regression, Decision Trees, Random Forest, Gradient Boosting, XGBoost) and view feature importances.
- **🌗 Theme Toggle:** Seamlessly switch between Light and Dark interface modes with matching custom cards and graphs.
- **📋 Log History:** Save prediction queries in-session to track valuation results.

---

## 📁 Project Structure

```
House-Rent-Prediction/
│
├── dataset/
│   └── house_rent.csv              # Auto-generated 3,500 record dataset
│
├── model/
│   ├── house_rent_model.pkl        # Best trained ML model binary (Gradient Boosting)
│   ├── scaler.pkl                  # Numeric scaling pipeline component
│   ├── encoder.pkl                 # Categorical encoding pipeline component
│   └── model_comparison.csv        # Precomputed performance benchmark logs
│
├── notebook/
│   └── House_Rent_Prediction.ipynb  # Comprehensive EDA and development notebook
│
├── app.py                          # Streamlit multi-page frontend dashboard
├── train_model.py                  # CLI pipeline script for data generation & training
├── requirements.txt                # Python environment dependency specifications
├── README.md                       # Comprehensive documentation
└── .gitignore                      # Git exclusion rules
```

---

## 📊 Model Training & Benchmarks

The machine learning models are trained on the dataset using a train-test split ratio of 80:20. Numeric columns are normalized via `StandardScaler`, and categorical parameters are parsed via `OneHotEncoder`.

| Algorithm Model | R² Score | Mean Absolute Error (MAE) | Root Mean Square Error (RMSE) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Gradient Boosting Regressor** | **0.9584** | **₹ 4,944** | **₹ 8,273** | **Selected Champion** |
| XGBoost Regressor | 0.9531 | ₹ 5,022 | ₹ 8,790 | Candidate |
| Random Forest Regressor | 0.9383 | ₹ 5,890 | ₹ 10,079 | Candidate |
| Decision Tree Regressor | 0.9124 | ₹ 7,231 | ₹ 12,011 | Candidate |
| Linear Regression | 0.8460 | ₹ 10,344 | ₹ 15,929 | Baseline |

---

## ⚙️ Installation & Usage Guide

### Prerequisites
- Python 3.8 or higher installed on your system.

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/house-rent-prediction.git
cd house-rent-prediction
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Data & Model Pipeline
Execute the CLI script to generate the synthetic housing dataset and save the trained model artifacts:
```bash
python train_model.py
```
This generates:
- `dataset/house_rent.csv` (3,500 rows)
- `model/house_rent_model.pkl`
- `model/scaler.pkl`
- `model/encoder.pkl`
- `model/model_comparison.csv`

### 5. Launch the Streamlit Web Application
Run the dashboard locally:
```bash
streamlit run app.py
```
The application will open automatically in your default browser at `http://localhost:8501`.

---

## 📈 Dataset Features Specification

- **BHK:** Number of bedrooms (Range: 1 - 5)
- **Bathrooms:** Number of bathrooms (Range: 1 - 5)
- **Size (Square Feet):** Total built-up area (Range: 250 - 6,000)
- **Floor Number:** The floor on which the apartment is located
- **Total Floors:** Total storeys in the building structure
- **Area Type:** Carpet Area, Super Area, or Built Area
- **City:** Mumbai, Delhi, Bangalore, Hyderabad, Chennai, Kolkata
- **Furnishing Status:** Furnished, Semi-Furnished, Unfurnished
- **Tenant Preferred:** Bachelors, Family, Bachelors/Family
- **Parking:** Covered Parking, Open Parking, No Parking
- **Monthly Rent (Target):** Calculated monthly rent in INR (₹)

---

## 🔮 Future Improvements

1. **Hyperparameter Tuning:** Implement GridSearchCV/Optuna for hyperparameter optimization of XGBoost and Gradient Boosting regressors.
2. **Deep Learning:** Introduce Multi-layer Perceptron (MLP) neural networks using TensorFlow or PyTorch.
3. **API Deployment:** Wrap the inference pipeline with FastAPI for external consumption.
4. **Geocoding:** Integrate map coordinates for precise location-based pricing premiums.

---

## 📄 License
This project is open-source and licensed under the [MIT License](LICENSE).
