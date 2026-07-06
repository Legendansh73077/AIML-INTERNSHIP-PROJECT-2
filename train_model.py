import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any

# Machine Learning imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Seed for reproducibility
np.random.seed(42)

def generate_house_rent_dataset(num_records: int = 3500) -> pd.DataFrame:
    """
    Generates a realistic synthetic house rent dataset with specified number of records.
    Contains statistical relations between inputs (BHK, Size, City, etc.) and Rent.
    """
    print(f"Generating {num_records} realistic records for House Rent dataset...")
    
    # 1. Cities and baseline monthly rent factors per sqft
    # Mumbai has highest cost, Kolkata has lowest.
    cities = ['Mumbai', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai', 'Kolkata']
    city_prob = [0.20, 0.18, 0.18, 0.16, 0.14, 0.14]
    selected_cities = np.random.choice(cities, size=num_records, p=city_prob)
    
    city_rent_factor = {
        'Mumbai': 2.6,
        'Delhi': 1.6,
        'Bangalore': 1.4,
        'Hyderabad': 1.0,
        'Chennai': 0.9,
        'Kolkata': 0.7
    }
    
    # 2. BHK (1 to 5)
    bhk_options = [1, 2, 3, 4, 5]
    bhk_prob = [0.35, 0.40, 0.18, 0.05, 0.02]
    bhk = np.random.choice(bhk_options, size=num_records, p=bhk_prob)
    
    # 3. Bathrooms: linked to BHK with some variations
    bathrooms = []
    for b in bhk:
        if b == 1:
            bath = 1
        elif b == 2:
            bath = np.random.choice([1, 2], p=[0.3, 0.7])
        elif b == 3:
            bath = np.random.choice([2, 3], p=[0.4, 0.6])
        elif b == 4:
            bath = np.random.choice([3, 4], p=[0.3, 0.7])
        else:  # 5 BHK
            bath = np.random.choice([4, 5], p=[0.2, 0.8])
        bathrooms.append(bath)
    bathrooms = np.array(bathrooms)
    
    # 4. Size (Square Feet) - depends on BHK
    sizes = []
    for b in bhk:
        if b == 1:
            size = np.random.randint(300, 700)
        elif b == 2:
            size = np.random.randint(600, 1200)
        elif b == 3:
            size = np.random.randint(1000, 1900)
        elif b == 4:
            size = np.random.randint(1800, 3200)
        else:  # 5 BHK
            size = np.random.randint(3000, 5500)
        sizes.append(size)
    sizes = np.array(sizes)
    
    # 5. Floors
    total_floors = []
    floor_number = []
    for _ in range(num_records):
        t_floor = np.random.choice(
            [1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 30, 40],
            p=[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.08, 0.07, 0.06, 0.04, 0.03, 0.02]
        )
        # Ground floor is 0
        f_num = np.random.randint(0, t_floor + 1)
        total_floors.append(t_floor)
        floor_number.append(f_num)
        
    total_floors = np.array(total_floors)
    floor_number = np.array(floor_number)
    
    # 6. Area Type
    area_types = ['Super Area', 'Carpet Area', 'Built Area']
    area_type = np.random.choice(area_types, size=num_records, p=[0.55, 0.35, 0.10])
    
    area_factor = {
        'Carpet Area': 1.15,
        'Super Area': 1.0,
        'Built Area': 1.05
    }
    
    # 7. Furnishing Status
    furnishing_statuses = ['Furnished', 'Semi-Furnished', 'Unfurnished']
    furnishing = np.random.choice(furnishing_statuses, size=num_records, p=[0.20, 0.55, 0.25])
    
    furnishing_factor = {
        'Furnished': 1.30,
        'Semi-Furnished': 1.08,
        'Unfurnished': 0.88
    }
    
    # 8. Tenant Preferred
    tenants = ['Bachelors', 'Family', 'Bachelors/Family']
    tenant_pref = np.random.choice(tenants, size=num_records, p=[0.25, 0.25, 0.50])
    
    tenant_factor = {
        'Bachelors': 0.96,
        'Family': 1.04,
        'Bachelors/Family': 1.0
    }
    
    # 9. Parking
    parking_types = ['No Parking', 'Open Parking', 'Covered Parking']
    parking = np.random.choice(parking_types, size=num_records, p=[0.30, 0.45, 0.25])
    
    parking_factor = {
        'Covered Parking': 1.12,
        'Open Parking': 1.03,
        'No Parking': 0.92
    }
    
    # 10. Rent Calculation with relationships and random noise
    rents = []
    base_sqft_rate = 22.0  # Base rate per square foot in India (typical avg tier-3 index)
    
    for i in range(num_records):
        sz = sizes[i]
        c = selected_cities[i]
        f_status = furnishing[i]
        a_type = area_type[i]
        t_pref = tenant_pref[i]
        p_type = parking[i]
        bhk_val = bhk[i]
        bath_val = bathrooms[i]
        fl_num = floor_number[i]
        t_fl = total_floors[i]
        
        # Calculate intermediate values
        city_f = city_rent_factor[c]
        furn_f = furnishing_factor[f_status]
        area_f = area_factor[a_type]
        ten_f = tenant_factor[t_pref]
        park_f = parking_factor[p_type]
        
        # BHK and Bathroom multiplier
        bhk_f = 1.0 + (bhk_val * 0.08)
        bath_bonus = bath_val * 1200
        
        # High rise premium
        floor_premium = 0
        if t_fl > 10 and fl_num > 5:
            # higher floor premium
            floor_premium = (fl_num - 5) * 200
            
        # Core scaling calculation
        rent = (sz * base_sqft_rate) * city_f * furn_f * area_f * ten_f * park_f * bhk_f + bath_bonus + floor_premium
        
        # Add random variations (+/- 15% noise)
        noise = np.random.normal(1.0, 0.12)
        rent = rent * noise
        
        # Round rent to realistic numbers (multiple of 500 or 1000)
        if rent < 15000:
            rent = round(rent / 500) * 500
        else:
            rent = round(rent / 1000) * 1000
            
        # Minimum rent constraint
        rent = max(rent, 3500)
        rents.append(int(rent))
        
    # Construct DataFrame
    df = pd.DataFrame({
        'BHK': bhk,
        'Bathrooms': bathrooms,
        'Size (Square Feet)': sizes,
        'Floor Number': floor_number,
        'Total Floors': total_floors,
        'Area Type': area_type,
        'City': selected_cities,
        'Furnishing Status': furnishing,
        'Tenant Preferred': tenant_pref,
        'Parking': parking,
        'Monthly Rent': rents
    })
    
    return df

def preprocess_and_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler, OneHotEncoder]:
    """
    Cleans dataset, removes duplicates, fits scaler and encoder, and splits into train/test sets.
    """
    print("Preprocessing data...")
    
    # Check for missing values (simulate checking, though synthetic has none)
    missing_count = df.isnull().sum().sum()
    print(f"Missing values found: {missing_count}")
    
    # Remove duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Removed {dup_count} duplicate records.")
    else:
        print("No duplicate records found.")
        
    # Feature & Label Separation
    X = df.drop(columns=['Monthly Rent'])
    y = df['Monthly Rent']
    
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Group columns
    num_cols = ['BHK', 'Bathrooms', 'Size (Square Feet)', 'Floor Number', 'Total Floors']
    cat_cols = ['Area Type', 'City', 'Furnishing Status', 'Tenant Preferred', 'Parking']
    
    # Initialize Scaler and Encoder
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    
    # Fit and transform
    X_train_num = scaler.fit_transform(X_train[num_cols])
    X_train_cat = encoder.fit_transform(X_train[cat_cols])
    
    X_test_num = scaler.transform(X_test[num_cols])
    X_test_cat = encoder.transform(X_test[cat_cols])
    
    # Combine processed features
    cat_feature_names = encoder.get_feature_names_out(cat_cols)
    all_feature_names = num_cols + list(cat_feature_names)
    
    X_train_processed = pd.DataFrame(np.hstack((X_train_num, X_train_cat)), columns=all_feature_names)
    X_test_processed = pd.DataFrame(np.hstack((X_test_num, X_test_cat)), columns=all_feature_names)
    
    return X_train_processed, X_test_processed, y_train, y_test, scaler, encoder

def evaluate_models(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> Dict[str, Dict[str, float]]:
    """
    Trains multiple regressor algorithms and compares their performance.
    """
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42, n_jobs=-1)
    }
    
    results = {}
    
    print("\nTraining and evaluating models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        # Calculate metrics
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        
        results[name] = {
            'model': model,
            'R2': float(r2),
            'MAE': float(mae),
            'MSE': float(mse),
            'RMSE': float(rmse)
        }
        print(f"{name} Results -> R2: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")
        
    return results

def main() -> None:
    # 1. Ensure directory structures
    os.makedirs('dataset', exist_ok=True)
    os.makedirs('model', exist_ok=True)
    
    # 2. Generate and save synthetic dataset
    df = generate_house_rent_dataset(3500)
    csv_path = os.path.join('dataset', 'house_rent.csv')
    df.to_csv(csv_path, index=False)
    print(f"Dataset successfully saved to: {csv_path}")
    
    # 3. Preprocess data
    X_train, X_test, y_train, y_test, scaler, encoder = preprocess_and_split(df)
    
    # 4. Evaluate and find the best model
    eval_results = evaluate_models(X_train, X_test, y_train, y_test)
    
    # Compare to pick best model based on R2 Score
    best_model_name = ""
    best_r2 = -float('inf')
    
    for name, metrics in eval_results.items():
        if metrics['R2'] > best_r2:
            best_r2 = metrics['R2']
            best_model_name = name
            
    print(f"\nBest Model identified: {best_model_name} with R2 Score of {best_r2:.4f}")
    best_model = eval_results[best_model_name]['model']
    
    # 5. Save model, scaler, and encoder using joblib
    model_save_path = os.path.join('model', 'house_rent_model.pkl')
    scaler_save_path = os.path.join('model', 'scaler.pkl')
    encoder_save_path = os.path.join('model', 'encoder.pkl')
    
    joblib.dump(best_model, model_save_path)
    joblib.dump(scaler, scaler_save_path)
    joblib.dump(encoder, encoder_save_path)
    
    print("\nArtifacts saved successfully:")
    print(f" - Model: {model_save_path}")
    print(f" - Scaler: {scaler_save_path}")
    print(f" - Encoder: {encoder_save_path}")
    
    # 6. Save a comparison summary table for Streamlit references
    summary_data = []
    for name, metrics in eval_results.items():
        summary_data.append({
            'Model': name,
            'R2 Score': metrics['R2'],
            'MAE': metrics['MAE'],
            'MSE': metrics['MSE'],
            'RMSE': metrics['RMSE']
        })
    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join('model', 'model_comparison.csv')
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"Model comparisons saved to: {summary_csv_path}")

if __name__ == '__main__':
    main()
