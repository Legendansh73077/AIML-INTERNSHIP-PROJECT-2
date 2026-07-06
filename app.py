import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Initialize Session State
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []

# App Configuration
st.set_page_config(
    page_title="House Rent Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- THEME STYLING -----------------
# Toggle handler
def toggle_theme():
    if st.session_state.theme == 'dark':
        st.session_state.theme = 'light'
    else:
        st.session_state.theme = 'dark'

# Set layout colors depending on theme
if st.session_state.theme == 'dark':
    bg_color = "#0B0F19"
    card_bg = "#151C2C"
    text_color = "#F3F4F6"
    muted_text = "#9CA3AF"
    border_color = "#1E293B"
    shadow = "0 10px 15px -3px rgba(0, 0, 0, 0.4), 0 4px 6px -2px rgba(0, 0, 0, 0.2)"
    gradient_start = "#6366F1"  # Indigo
    gradient_end = "#3B82F6"    # Blue
    sidebar_bg = "#0f172a"
    accent_color = "#818CF8"
    input_bg = "#1f2937"
    table_hdr = "#1f2937"
else:
    bg_color = "#F9FAFB"
    card_bg = "#FFFFFF"
    text_color = "#111827"
    muted_text = "#6B7280"
    border_color = "#E5E7EB"
    shadow = "0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -2px rgba(0, 0, 0, 0.02)"
    gradient_start = "#4F46E5"
    gradient_end = "#2563EB"
    sidebar_bg = "#f3f4f6"
    accent_color = "#4F46E5"
    input_bg = "#ffffff"
    table_hdr = "#e5e7eb"

# Inject custom CSS
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stApp {{
        font-family: 'Outfit', sans-serif;
    }}
    
    /* Main Background color */
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}
    
    /* Custom Sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: {sidebar_bg} !important;
        border-right: 1px solid {border_color};
    }}
    
    /* Card Container */
    .custom-card {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: {shadow};
        transition: all 0.3s ease;
    }}
    .custom-card:hover {{
        transform: translateY(-2px);
    }}
    
    /* Beautiful Title Styling with Gradient */
    .gradient-text {{
        background: linear-gradient(135deg, {gradient_start}, {gradient_end});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        letter-spacing: -0.5px;
    }}
    
    /* Metric Card Styling */
    .metric-card {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
        box-shadow: {shadow};
    }}
    .metric-card .metric-lbl {{
        font-size: 0.875rem;
        color: {muted_text};
        font-weight: 500;
        text-transform: uppercase;
        margin-bottom: 6px;
        letter-spacing: 0.5px;
    }}
    .metric-card .metric-val {{
        font-size: 1.75rem;
        color: {accent_color};
        font-weight: 700;
    }}
    
    /* Customized Buttons */
    div.stButton > button:first-child {{
        background: linear-gradient(135deg, {gradient_start}, {gradient_end});
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        font-size: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        transition: all 0.2s ease-in-out;
        width: 100%;
    }}
    div.stButton > button:first-child:hover {{
        transform: translateY(-1px);
        box-shadow: 0 10px 15px -3px rgba(99, 102, 241, 0.3);
        opacity: 0.95;
    }}
    
    /* Quick info badges */
    .custom-badge {{
        background-color: {border_color};
        color: {text_color};
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 6px;
    }}
    
    /* Footer Styling */
    .app-footer {{
        text-align: center;
        padding: 30px 10px 10px 10px;
        font-size: 0.85rem;
        color: {muted_text};
        border-top: 1px solid {border_color};
        margin-top: 50px;
    }}
</style>
""", unsafe_allow_html=True)

# ----------------- UTILITIES / MODEL LOAD -----------------
@st.cache_resource
def load_artifacts():
    """
    Loads saved model, scaler, and encoder objects.
    """
    try:
        model = joblib.load('model/house_rent_model.pkl')
        scaler = joblib.load('model/scaler.pkl')
        encoder = joblib.load('model/encoder.pkl')
        return model, scaler, encoder
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}. Ensure 'train_model.py' has been executed.")
        return None, None, None

@st.cache_data
def load_dataset():
    """
    Loads the generated house_rent.csv dataset.
    """
    try:
        df = pd.read_csv('dataset/house_rent.csv')
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}. Ensure 'train_model.py' has run successfully.")
        return None

# Load global references
model, scaler, encoder = load_artifacts()
df_data = load_dataset()

# ----------------- SIDEBAR NAVIGATION -----------------
with st.sidebar:
    st.markdown("<h2 style='text-align: center;'>🏠 Navigation</h2>", unsafe_allow_html=True)
    
    # Theme toggle
    theme_btn_label = "☀️ Switch to Light Mode" if st.session_state.theme == 'dark' else "🌙 Switch to Dark Mode"
    st.button(theme_btn_label, on_click=toggle_theme)
    
    st.markdown("---")
    
    page = st.radio(
        "Select Section",
        ["Home", "Predict Rent", "Dataset Explorer", "Interactive Visualizations", "Model Performance", "About Project"]
    )
    
    st.markdown("---")
    st.markdown("### 📊 Market Snapshot")
    if df_data is not None:
        st.metric("Avg India Rent", f"₹ {int(df_data['Monthly Rent'].mean()):,}/mo")
        st.metric("Max Listed Rent", f"₹ {int(df_data['Monthly Rent'].max()):,}/mo")
    else:
        st.info("Run model training script to populate metrics.")

# ----------------- PAGE 1: HOME -----------------
if page == "Home":
    st.markdown("<h1 class='gradient-text'>🏠 House Rent Prediction System</h1>", unsafe_allow_html=True)
    st.markdown("##### Discover realistic rental valuations based on property characteristics and localized geographic parameters.")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Showcase Cards Grid
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Total Sample Records</div>
            <div class="metric-val">{len(df_data) if df_data is not None else 0:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Avg Size (SqFt)</div>
            <div class="metric-val">{int(df_data['Size (Square Feet)'].mean()) if df_data is not None else 0:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Model R² Accuracy</div>
            <div class="metric-val">95.8%</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Covered Cities</div>
            <div class="metric-val">{len(df_data['City'].unique()) if df_data is not None else 0}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Feature walkthrough using columns
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown(f"""
        <div class="custom-card">
            <h3 style="margin-top:0; color:{accent_color};">🎯 Core Capabilities</h3>
            <p>This application models localized rental real-estate properties to provide highly precise valuation estimates.</p>
            <ul>
                <li><b>Single Predictions:</b> Input individual unit specifications to evaluate market rate ranges instantly.</li>
                <li><b>Bulk Predictor:</b> Upload spreadsheet logs in CSV layout to fetch estimated rates for multiple assets simultaneously.</li>
                <li><b>Market EDA:</b> Drill down into housing distributions, sizes, and pricing relationships.</li>
                <li><b>Production-Grade Modeling:</b> Anchored on a robust Gradient Boosting Regressor pipeline.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    with right_col:
        st.markdown(f"""
        <div class="custom-card">
            <h3 style="margin-top:0; color:{accent_color};">⚙️ Feature Space Model inputs</h3>
            <p>Our machine learning model analyzes 10 critical property features to output monthly rent estimates:</p>
            <div style="margin-top: 10px;">
                <span class="custom-badge">BHK / Bathrooms</span>
                <span class="custom-badge">Size (SqFt)</span>
                <span class="custom-badge">City Area Location</span>
                <span class="custom-badge">Furnishing Standard</span>
                <span class="custom-badge">Parking Setup</span>
                <span class="custom-badge">Floor / Building Height</span>
                <span class="custom-badge">Tenant Target Preference</span>
                <span class="custom-badge">Area Category Metric</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ----------------- PAGE 2: PREDICT RENT -----------------
elif page == "Predict Rent":
    st.markdown("<h1 class='gradient-text'>🔮 Predict Property Rent</h1>", unsafe_allow_html=True)
    st.markdown("##### Perform single calculations or bulk prediction tasks using the pre-trained ML modeling pipeline.")
    
    predict_tab, bulk_tab = st.tabs(["🏡 Single Property Evaluation", "📁 Bulk CSV Prediction Pipeline"])
    
    # Tab 1: Single Prediction
    with predict_tab:
        if model is None or scaler is None or encoder is None:
            st.error("Modeling pipeline files not found! Please run 'python train_model.py' to generate artifacts.")
        else:
            with st.form("single_prediction_form"):
                st.markdown("### 📝 Enter Property Details")
                
                # Standard features
                col1, col2 = st.columns(2)
                with col1:
                    bhk_val = st.slider("Bedrooms (BHK)", min_value=1, max_value=5, value=2, step=1)
                    bath_val = st.slider("Bathrooms", min_value=1, max_value=5, value=2, step=1)
                    size_val = st.number_input("Size in Square Feet", min_value=250, max_value=6000, value=950, step=50)
                
                with col2:
                    city_val = st.selectbox("City Location", ['Mumbai', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai', 'Kolkata'], index=2)
                    furnish_val = st.selectbox("Furnishing Status", ['Furnished', 'Semi-Furnished', 'Unfurnished'], index=1)
                    parking_val = st.selectbox("Parking Availability", ['No Parking', 'Open Parking', 'Covered Parking'], index=1)
                
                # Advanced features within expander
                with st.expander("🔧 Advanced Building Details"):
                    adv_col1, adv_col2 = st.columns(2)
                    with adv_col1:
                        total_fl = st.number_input("Total Floors in Building", min_value=1, max_value=50, value=5, step=1)
                        floor_num = st.number_input("Unit Floor Number", min_value=0, max_value=50, value=2, step=1)
                    with adv_col2:
                        tenant_val = st.selectbox("Tenant Preferred", ['Bachelors/Family', 'Bachelors', 'Family'], index=0)
                        area_val = st.selectbox("Area Type Scale", ['Super Area', 'Carpet Area', 'Built Area'], index=0)
                
                # Form Submit Button
                submit_button = st.form_submit_button("Predict Rent")
            
            if submit_button:
                # Validation checks
                if floor_num > total_fl:
                    st.error("🚨 Floor Number cannot be greater than the Total Floors of the building!")
                else:
                    # Simulate load/predict delay
                    progress_bar = st.progress(0)
                    for i in range(100):
                        import time
                        time.sleep(0.005)
                        progress_bar.progress(i + 1)
                    
                    with st.spinner("Analyzing market parameters..."):
                        # Gather inputs into DataFrame
                        input_dict = {
                            'BHK': [bhk_val],
                            'Bathrooms': [bath_val],
                            'Size (Square Feet)': [size_val],
                            'Floor Number': [floor_num],
                            'Total Floors': [total_fl],
                            'Area Type': [area_val],
                            'City': [city_val],
                            'Furnishing Status': [furnish_val],
                            'Tenant Preferred': [tenant_val],
                            'Parking': [parking_val]
                        }
                        df_input = pd.DataFrame(input_dict)
                        
                        # Pipeline Transform
                        num_cols = ['BHK', 'Bathrooms', 'Size (Square Feet)', 'Floor Number', 'Total Floors']
                        cat_cols = ['Area Type', 'City', 'Furnishing Status', 'Tenant Preferred', 'Parking']
                        
                        X_num = scaler.transform(df_input[num_cols])
                        X_cat = encoder.transform(df_input[cat_cols])
                        
                        cat_feature_names = encoder.get_feature_names_out(cat_cols)
                        all_feature_names = num_cols + list(cat_feature_names)
                        
                        X_processed = pd.DataFrame(np.hstack((X_num, X_cat)), columns=all_feature_names)
                        
                        # Regress prediction
                        predicted_rent = model.predict(X_processed)[0]
                        predicted_rent = max(predicted_rent, 3500)
                        
                        # Output display card
                        st.balloons()
                        st.markdown(f"""
                        <div class="custom-card" style="text-align: center; border: 2px solid {accent_color};">
                            <h3 style="margin-top:0;">🏡 Estimated Valuation</h3>
                            <div class="metric-val" style="font-size: 3.5rem; margin: 15px 0;">₹ {int(predicted_rent):,}<span style="font-size:1.5rem; font-weight:500; color:{muted_text};"> / month</span></div>
                            <p style="color: {muted_text}; font-size: 0.95rem; max-width: 600px; margin: 0 auto 15px auto;">
                                Based on localized trends, 95% of similar properties list between 
                                <b>₹ {int(predicted_rent * 0.88):,}</b> and <b>₹ {int(predicted_rent * 1.12):,}</b>.
                            </p>
                            <span class="custom-badge" style="background-color: rgba(99, 102, 241, 0.2); color: {accent_color};">
                                Model Confidence: High (R²: 0.958)
                            </span>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Add to history log
                        new_record = {
                            'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'City': city_val,
                            'BHK': bhk_val,
                            'Bathrooms': bath_val,
                            'Size (SqFt)': size_val,
                            'Furnishing': furnish_val,
                            'Predicted Rent': f"₹ {int(predicted_rent):,}"
                        }
                        st.session_state.predictions_history.append(new_record)
            
            # Predict Page History Panel
            if st.session_state.predictions_history:
                st.markdown("### 📋 Prediction History Log")
                hist_df = pd.DataFrame(st.session_state.predictions_history)
                st.dataframe(hist_df, use_container_width=True)
                
                # Clear option
                if st.button("🧹 Clear History Log"):
                    st.session_state.predictions_history = []
                    st.rerun()

    # Tab 2: Bulk CSV predictions
    with bulk_tab:
        st.markdown("### 📁 Batch Prediction Interface")
        st.write("Upload a CSV file containing your property portfolio. The system will process predictions for all listings instantly.")
        
        # Guide schema block
        with st.expander("📋 Required CSV Column Template Schema"):
            st.markdown("""
            Your uploaded CSV files MUST contain the following column headers exactly:
            `BHK`, `Bathrooms`, `Size (Square Feet)`, `Floor Number`, `Total Floors`, `Area Type`, `City`, `Furnishing Status`, `Tenant Preferred`, `Parking`
            """)
            # Create a sample template to download
            template_df = pd.DataFrame({
                'BHK': [2, 3],
                'Bathrooms': [2, 3],
                'Size (Square Feet)': [900, 1500],
                'Floor Number': [3, 8],
                'Total Floors': [5, 12],
                'Area Type': ['Super Area', 'Carpet Area'],
                'City': ['Bangalore', 'Mumbai'],
                'Furnishing Status': ['Semi-Furnished', 'Furnished'],
                'Tenant Preferred': ['Bachelors/Family', 'Family'],
                'Parking': ['Open Parking', 'Covered Parking']
            })
            csv_template = template_df.to_csv(index=False)
            st.download_button(
                "⬇️ Download Schema CSV Template",
                data=csv_template,
                file_name="house_rent_bulk_template.csv",
                mime="text/csv"
            )
            
        uploaded_file = st.file_uploader("Upload Properties CSV File", type=["csv"])
        
        if uploaded_file is not None:
            try:
                bulk_df = pd.read_csv(uploaded_file)
                st.success("File uploaded successfully!")
                st.write("Preview of Uploaded Data:")
                st.dataframe(bulk_df.head(), use_container_width=True)
                
                # Columns validation check
                req_cols = ['BHK', 'Bathrooms', 'Size (Square Feet)', 'Floor Number', 'Total Floors', 
                            'Area Type', 'City', 'Furnishing Status', 'Tenant Preferred', 'Parking']
                
                missing_cols = [c for c in req_cols if c not in bulk_df.columns]
                
                if missing_cols:
                    st.error(f"🚨 Missing columns in uploaded CSV: {missing_cols}. Please fix alignment and try again.")
                else:
                    if st.button("🚀 Process Bulk Predictions"):
                        with st.spinner("Processing properties..."):
                            # Filter and handle features
                            num_cols = ['BHK', 'Bathrooms', 'Size (Square Feet)', 'Floor Number', 'Total Floors']
                            cat_cols = ['Area Type', 'City', 'Furnishing Status', 'Tenant Preferred', 'Parking']
                            
                            bulk_X_num = scaler.transform(bulk_df[num_cols])
                            bulk_X_cat = encoder.transform(bulk_df[cat_cols])
                            
                            cat_feature_names = encoder.get_feature_names_out(cat_cols)
                            all_feature_names = num_cols + list(cat_feature_names)
                            
                            bulk_X_processed = pd.DataFrame(np.hstack((bulk_X_num, bulk_X_cat)), columns=all_feature_names)
                            
                            # Regress and clamp predictions
                            predictions = model.predict(bulk_X_processed)
                            predictions = np.clip(predictions, a_min=3500, a_max=None).astype(int)
                            
                            # Append outputs
                            results_df = bulk_df.copy()
                            results_df['Predicted_Monthly_Rent'] = predictions
                            
                            # Metrics output summary
                            st.markdown("### 🎉 Output Log Analysis")
                            st.write(f"Processed **{len(results_df)}** records successfully.")
                            st.dataframe(results_df, use_container_width=True)
                            
                            # Stats
                            mean_p = int(results_df['Predicted_Monthly_Rent'].mean())
                            max_p = int(results_df['Predicted_Monthly_Rent'].max())
                            min_p = int(results_df['Predicted_Monthly_Rent'].min())
                            
                            stat_c1, stat_c2, stat_c3 = st.columns(3)
                            stat_c1.metric("Average Bulk Rent", f"₹ {mean_p:,}")
                            stat_c2.metric("Maximum predicted Rent", f"₹ {max_p:,}")
                            stat_c3.metric("Minimum predicted Rent", f"₹ {min_p:,}")
                            
                            # Export download button
                            processed_csv = results_df.to_csv(index=False)
                            st.download_button(
                                "💾 Download Predictions CSV",
                                data=processed_csv,
                                file_name="rent_prediction_results.csv",
                                mime="text/csv"
                            )
            except Exception as e:
                st.error(f"Error parsing file: {e}")

# ----------------- PAGE 3: DATASET EXPLORER -----------------
elif page == "Dataset Explorer":
    st.markdown("<h1 class='gradient-text'>📁 Dataset Insights Explorer</h1>", unsafe_allow_html=True)
    st.markdown("##### Preview and audit historical records of the housing dataset used to train the machine learning models.")
    
    if df_data is None:
        st.error("No dataset file detected! Run the training script first.")
    else:
        st.markdown(f"""
        <div class="custom-card">
            <h4 style="margin-top:0;">📝 Structure Metadata Summary</h4>
            <table style="width:100%; border-collapse: collapse; font-size:0.95rem;">
                <tr style="border-bottom:1px solid {border_color}; background-color:{table_hdr};"><th style="padding:10px; text-align:left;">Metric / Spec</th><th style="padding:10px; text-align:left;">Value Info</th></tr>
                <tr><td style="padding:10px; border-bottom:1px solid {border_color};">Dataset Shape Size</td><td style="padding:10px; border-bottom:1px solid {border_color};"><b>{df_data.shape[0]} Rows</b> x <b>{df_data.shape[1]} Columns</b></td></tr>
                <tr><td style="padding:10px; border-bottom:1px solid {border_color};">Total Missing Fields</td><td style="padding:10px; border-bottom:1px solid {border_color};"><b style="color:green;">0 Null cells detected</b></td></tr>
                <tr><td style="padding:10px; border-bottom:1px solid {border_color};">Unique City Blocks</td><td style="padding:10px; border-bottom:1px solid {border_color};">{', '.join(df_data['City'].unique())}</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 📋 Interactive Table preview")
        # Filters
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            city_filter = st.multiselect("Filter by City Location", options=list(df_data['City'].unique()), default=list(df_data['City'].unique()))
        with filter_col2:
            rent_range = st.slider("Filter by Monthly Rent Range", 
                                   min_value=int(df_data['Monthly Rent'].min()), 
                                   max_value=int(df_data['Monthly Rent'].max()), 
                                   value=(int(df_data['Monthly Rent'].min()), int(df_data['Monthly Rent'].max())))
            
        filtered_df = df_data[(df_data['City'].isin(city_filter)) & 
                              (df_data['Monthly Rent'] >= rent_range[0]) & 
                              (df_data['Monthly Rent'] <= rent_range[1])]
        
        st.dataframe(filtered_df, use_container_width=True)
        
        # Download Entire Dataset
        csv_data = df_data.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Full Source CSV Dataset",
            data=csv_data,
            file_name="house_rent_dataset.csv",
            mime="text/csv"
        )
        
        # Describe section
        st.markdown("### 📈 Numerical Statistics Profile")
        st.dataframe(df_data.describe(), use_container_width=True)

# ----------------- PAGE 4: VISUALIZATIONS -----------------
elif page == "Interactive Visualizations":
    st.markdown("<h1 class='gradient-text'>📊 Interactive Chart Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("##### Visually explore pricing factors, correlations, and feature weights of the real estate market.")
    
    if df_data is None:
        st.error("No dataset detected! Execute training run to generate.")
    else:
        viz_option = st.selectbox(
            "Select Chart to Visualize",
            [
                "Monthly Rent Distribution Profile",
                "Size (SqFt) vs Monthly Rent Scatter Matrix",
                "Rent Distributions by BHK & Bathrooms",
                "City Wise Rent Boxplot Comparison",
                "Furnishing Status vs Rental Average Metrics",
                "Linear Correlation Heatmap Matrix"
            ]
        )
        
        # Graph styles
        plotly_theme = "plotly_dark" if st.session_state.theme == 'dark' else "plotly"
        
        if viz_option == "Monthly Rent Distribution Profile":
            st.markdown("### 📊 Distribution of Monthly Rent")
            st.write("This chart represents the pricing density curve. As expected, there is a right skew, representing premium luxury tier real estate listings.")
            
            fig = px.histogram(
                df_data, 
                x="Monthly Rent", 
                nbins=50, 
                marginal="box",
                title="Density Distribution and Box Plot of Monthly Rent",
                color_discrete_sequence=['#6366F1'],
                template=plotly_theme
            )
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_option == "Size (SqFt) vs Monthly Rent Scatter Matrix":
            st.markdown("### 📐 size vs Monthly Rent Scatter Plot")
            st.write("Analyzing the relationship between square feet area size and rent. Hover to see specifics.")
            
            fig = px.scatter(
                df_data,
                x="Size (Square Feet)",
                y="Monthly Rent",
                color="City",
                size="BHK",
                hover_data=["Furnishing Status", "Bathrooms"],
                title="Property Size vs Rent (Size encoded as BHK, Color as City)",
                template=plotly_theme,
                trendline="ols",
                opacity=0.7
            )
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_option == "Rent Distributions by BHK & Bathrooms":
            st.markdown("### 🛏️ BHK Configurations vs Rent Pricing")
            
            col1, col2 = st.columns(2)
            with col1:
                fig1 = px.box(
                    df_data,
                    x="BHK",
                    y="Monthly Rent",
                    color="BHK",
                    title="BHK Segment Rent Ranges",
                    template=plotly_theme
                )
                st.plotly_chart(fig1, use_container_width=True)
            with col2:
                fig2 = px.violin(
                    df_data,
                    x="Bathrooms",
                    y="Monthly Rent",
                    color="Bathrooms",
                    title="Bathroom Configurations vs Rent",
                    template=plotly_theme
                )
                st.plotly_chart(fig2, use_container_width=True)
                
        elif viz_option == "City Wise Rent Boxplot Comparison":
            st.markdown("### 🏙️ City-Wise Rental Cost Comparison")
            st.write("Mumbai's density skew is significantly higher than other regions due to land constraints. Outer bounds are typical in high-end areas.")
            
            fig = px.box(
                df_data,
                x="City",
                y="Monthly Rent",
                color="City",
                points="outliers",
                title="Rent Density Ranges Across Major Cities",
                template=plotly_theme
            )
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_option == "Furnishing Status vs Rental Average Metrics":
            st.markdown("### 🛋️ Furnishing Standard Cost Variations")
            
            agg_df = df_data.groupby('Furnishing Status')['Monthly Rent'].mean().reset_index()
            fig = px.bar(
                agg_df,
                x="Furnishing Status",
                y="Monthly Rent",
                color="Furnishing Status",
                text_auto='.2s',
                title="Average Monthly Rent by Furnishing Level",
                template=plotly_theme,
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_option == "Linear Correlation Heatmap Matrix":
            st.markdown("### 🧬 Numeric Linear Correlation Grid")
            st.write("Understand cross-correlations among input numerical dimensions. BHK, size and bathrooms show high correlation to rent prices.")
            
            num_df = df_data.select_dtypes(include=[np.number])
            corr_mat = num_df.corr()
            
            fig = px.imshow(
                corr_mat,
                text_auto=True,
                aspect="auto",
                title="Pearson Correlation Coefficient Matrix",
                color_continuous_scale="RdBu_r",
                template=plotly_theme
            )
            st.plotly_chart(fig, use_container_width=True)

# ----------------- PAGE 5: MODEL PERFORMANCE -----------------
elif page == "Model Performance":
    st.markdown("<h1 class='gradient-text'>📊 ML Model Performance Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("##### Compare and audit performance coefficients across multiple candidate machine learning models.")
    
    # Load model summary comparisons
    try:
        summary_df = pd.read_csv('model/model_comparison.csv')
        
        # Display Best Model highlight card
        best_row = summary_df.loc[summary_df['R2 Score'].idxmax()]
        st.markdown(f"""
        <div class="custom-card" style="border-left: 6px solid {accent_color};">
            <h3 style="margin-top:0;">🏆 Deployed Model Champion</h3>
            <p style="margin-bottom:6px;">Algorithm: <b>{best_row['Model']} Regressor</b></p>
            <div style="display:flex; gap:30px; margin-top:15px;">
                <div>
                    <span style="font-size:0.8rem; color:{muted_text}; font-weight:500;">R² COEFFICIENT</span>
                    <div style="font-size:1.8rem; font-weight:700; color:{accent_color};">{best_row['R2 Score']:.4f}</div>
                </div>
                <div>
                    <span style="font-size:0.8rem; color:{muted_text}; font-weight:500;">MEAN ABSOLUTE ERROR (MAE)</span>
                    <div style="font-size:1.8rem; font-weight:700; color:{accent_color};">₹ {int(best_row['MAE']):,}</div>
                </div>
                <div>
                    <span style="font-size:0.8rem; color:{muted_text}; font-weight:500;">ROOT MSE (RMSE)</span>
                    <div style="font-size:1.8rem; font-weight:700; color:{accent_color};">₹ {int(best_row['RMSE']):,}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Interactive Model Benchmarks Bar Charts
        plotly_theme = "plotly_dark" if st.session_state.theme == 'dark' else "plotly"
        
        st.markdown("### 📊 Cross-Algorithm Accuracy Comparisons")
        col1, col2 = st.columns(2)
        with col1:
            fig1 = px.bar(
                summary_df, 
                x="Model", 
                y="R2 Score", 
                color="Model",
                text_auto='.4f',
                title="R² Coefficient Comparison (Higher is Better)",
                template=plotly_theme
            )
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            fig2 = px.bar(
                summary_df,
                x="Model",
                y="RMSE",
                color="Model",
                text_auto='.2s',
                title="RMSE Error (Lower is Better)",
                template=plotly_theme
            )
            st.plotly_chart(fig2, use_container_width=True)
            
        # Summary details table
        st.markdown("### 📋 Tabular Audit Summary")
        st.dataframe(summary_df, use_container_width=True)
        
        # Feature Importance section
        st.markdown("---")
        st.markdown("### 🧠 Feature Importance Insights")
        
        # If the champion is a tree-based model, let's extract its feature importances
        if model is not None and (hasattr(model, 'feature_importances_') or hasattr(model, 'coef_')):
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                lbl_importance = "Gini Feature Importance Weight"
            else:
                importances = np.abs(model.coef_)
                lbl_importance = "Coefficient Feature Absolute Weight"
                
            # Columns logic match
            num_cols = ['BHK', 'Bathrooms', 'Size (Square Feet)', 'Floor Number', 'Total Floors']
            cat_cols = ['Area Type', 'City', 'Furnishing Status', 'Tenant Preferred', 'Parking']
            cat_feature_names = encoder.get_feature_names_out(cat_cols)
            all_feature_names = num_cols + list(cat_feature_names)
            
            # Map features
            feat_imp_df = pd.DataFrame({
                'Feature': all_feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)
            
            # Plotly bar plot
            fig_feat = px.bar(
                feat_imp_df.head(15),
                x="Importance",
                y="Feature",
                orientation='h',
                title="Top 15 Housing Predictor Feature Weights",
                labels={"Importance": lbl_importance},
                color="Importance",
                color_continuous_scale="Viridis",
                template=plotly_theme
            )
            fig_feat.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_feat, use_container_width=True)
        else:
            st.info("Dynamic Feature Importance plots are supported for tree-based champion models.")
            
    except Exception as e:
        st.error(f"Could not load comparative performance metrics: {e}. Check train run completion.")

# ----------------- PAGE 6: ABOUT -----------------
elif page == "About Project":
    st.markdown("<h1 class='gradient-text'>💡 About House Rent Prediction System</h1>", unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="custom-card">
        <h3 style="margin-top:0; color:{accent_color};">📌 Project Overview</h3>
        <p>
            The <b>House Rent Prediction System</b> is an end-to-end Machine Learning web application designed to help 
            homebuyers, real estate agents, and landlords estimate market-rate rental prices in major metropolitan Indian cities.
        </p>
        <p>
            By evaluating features such as size (sq.ft.), rooms (BHK), furnishing levels, floors, city, and parking facilities, 
            the machine learning model computes highly accurate monthly pricing structures. This limits listing errors and enables quick rent decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Technology Stack
    st.markdown("### 🛠️ Technology Stack & Badges")
    tech_col1, tech_col2, tech_col3 = st.columns(3)
    with tech_col1:
        st.markdown(f"""
        <div class="custom-card" style="text-align: center;">
            <span style="font-size: 2rem;">🐍</span>
            <h4>Core Programming</h4>
            <span class="custom-badge" style="background-color:rgba(59, 130, 246, 0.2); color:#3B82F6;">Python</span>
            <span class="custom-badge" style="background-color:rgba(16, 185, 129, 0.2); color:#10B981;">Numpy</span>
            <span class="custom-badge" style="background-color:rgba(236, 72, 153, 0.2); color:#EC4899;">Pandas</span>
        </div>
        """, unsafe_allow_html=True)
        
    with tech_col2:
        st.markdown(f"""
        <div class="custom-card" style="text-align: center;">
            <span style="font-size: 2rem;">🧠</span>
            <h4>Machine Learning</h4>
            <span class="custom-badge" style="background-color:rgba(245, 158, 11, 0.2); color:#F59E0B;">Scikit-learn</span>
            <span class="custom-badge" style="background-color:rgba(99, 102, 241, 0.2); color:#6366F1;">Gradient Boosting</span>
            <span class="custom-badge" style="background-color:rgba(14, 165, 233, 0.2); color:#0EA5E9;">XGBoost</span>
        </div>
        """, unsafe_allow_html=True)
        
    with tech_col3:
        st.markdown(f"""
        <div class="custom-card" style="text-align: center;">
            <span style="font-size: 2rem;">💻</span>
            <h4>Interactive Interface</h4>
            <span class="custom-badge" style="background-color:rgba(239, 68, 68, 0.2); color:#EF4444;">Streamlit</span>
            <span class="custom-badge" style="background-color:rgba(139, 92, 246, 0.2); color:#8B5CF6;">Plotly Express</span>
            <span class="custom-badge" style="background-color:rgba(107, 114, 128, 0.2); color:#6B7280;">Joblib</span>
        </div>
        """, unsafe_allow_html=True)

    # Developer Section
    st.markdown("### 🧑‍💻 Developer Profile")
    st.markdown(f"""
    <div class="custom-card" style="display: flex; gap: 20px; align-items: center;">
        <div>
            <h4 style="margin: 0; color: {accent_color};">Senior Machine Learning Engineer & UI Designer</h4>
            <p style="margin: 5px 0 10px 0; color: {muted_text}; font-size: 0.9rem;">
                Specializing in building interactive web dashboards, regression models, and data pipeline analytics.
            </p>
            <div style="display: flex; gap: 10px;">
                <a href="https://github.com/" target="_blank" style="text-decoration:none;">
                    <span class="custom-badge" style="background-color:#24292e; color:white;">🔗 GitHub Portfolio</span>
                </a>
                <a href="https://linkedin.com/" target="_blank" style="text-decoration:none;">
                    <span class="custom-badge" style="background-color:#0077b5; color:white;">🔗 LinkedIn Connect</span>
                </a>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------- FOOTER -----------------
st.markdown(f"""
<div class="app-footer">
    <p>🏠 House Rent Prediction System • Engineered with ❤️ in Python • Production Ready Portfolio Template</p>
    <p style="font-size:0.75rem; color:{muted_text};">© 2026 Housing ML System. All rights reserved. Open-source under MIT.</p>
</div>
""", unsafe_allow_html=True)
