# Import necessary libraries
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Financial Inclusion in Africa",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🌍 Financial Inclusion Prediction in Africa")
st.markdown("""
This application predicts which individuals are most likely to have or use a bank account 
based on demographic information from East African countries.
""")

# Sidebar for navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox("Choose a section", 
                               ["Data Exploration", "Data Preprocessing", "Model Training", "Make Predictions"])

# Load dataset function
@st.cache_data
def load_data():
    # Load the actual dataset
    df = pd.read_csv('Financial_inclusion_dataset.csv')
    
    # Convert bank_account from Yes/No to 1/0
    df['bank_account'] = df['bank_account'].map({'Yes': 1, 'No': 0})
    
    return df

# Load the data
df = load_data()

# Data Exploration Section
if app_mode == "Data Exploration":
    st.header("📊 Data Exploration")
    
    # Display dataset info
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Samples", len(df))
    
    with col2:
        st.metric("Number of Features", len(df.columns) - 1)  # Excluding target
    
    with col3:
        st.metric("Financial Inclusion Rate", f"{df['bank_account'].mean()*100:.1f}%")
    
    # Show first few rows
    st.subheader("First 10 Rows of the Dataset")
    st.dataframe(df.head(10))
    
    # Show dataset statistics
    st.subheader("Dataset Statistics")
    st.dataframe(df.describe())
    
    # Data visualization
    st.subheader("Data Visualizations")
    
    # Create tabs for different visualizations
    viz_tab1, viz_tab2, viz_tab3 = st.tabs(["Distribution Analysis", "Categorical Analysis", "Correlation Analysis"])
    
    with viz_tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution
            fig = px.histogram(df, x='age_of_respondent', 
                              title='Distribution of Age',
                              color_discrete_sequence=['#1f77b4'])
            fig.update_layout(xaxis_title='Age', yaxis_title='Count')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Household size distribution
            fig = px.histogram(df, x='household_size', 
                              title='Distribution of Household Size',
                              color_discrete_sequence=['#ff7f0e'])
            fig.update_layout(xaxis_title='Household Size', yaxis_title='Count')
            st.plotly_chart(fig, use_container_width=True)
    
    with viz_tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            # Location type vs bank account
            location_bank = pd.crosstab(df['location_type'], df['bank_account'], normalize='index') * 100
            location_bank = location_bank.reset_index()
            location_bank = location_bank.melt(id_vars='location_type', 
                                              value_vars=[0, 1], 
                                              var_name='bank_account', 
                                              value_name='percentage')
            
            fig = px.bar(location_bank, x='location_type', y='percentage', 
                        color='bank_account', barmode='group',
                        title='Bank Account Ownership by Location Type',
                        labels={'bank_account': 'Has Bank Account', 'percentage': 'Percentage'},
                        color_discrete_map={0: '#d62728', 1: '#2ca02c'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Education level vs bank account
            education_bank = pd.crosstab(df['education_level'], df['bank_account'], normalize='index') * 100
            education_bank = education_bank.reset_index()
            education_bank = education_bank.melt(id_vars='education_level', 
                                               value_vars=[0, 1], 
                                               var_name='bank_account', 
                                               value_name='percentage')
            
            fig = px.bar(education_bank, x='education_level', y='percentage', 
                        color='bank_account', barmode='group',
                        title='Bank Account Ownership by Education Level',
                        labels={'bank_account': 'Has Bank Account', 'percentage': 'Percentage'},
                        color_discrete_map={0: '#d62728', 1: '#2ca02c'})
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
    
    with viz_tab3:
        # Create a correlation matrix for numerical variables
        numerical_cols = ['household_size', 'age_of_respondent', 'bank_account']
        corr_matrix = df[numerical_cols].corr()
        
        fig = px.imshow(corr_matrix, 
                       text_auto=True, 
                       aspect="auto",
                       title='Correlation Matrix of Numerical Variables',
                       color_continuous_scale='RdBu_r')
        st.plotly_chart(fig, use_container_width=True)

# Data Preprocessing Section
elif app_mode == "Data Preprocessing":
    st.header("🔧 Data Preprocessing")
    
    # Show missing values
    st.subheader("Missing Values Analysis")
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Column': missing_data.index,
        'Missing Values': missing_data.values,
        'Percentage': missing_percent.values
    })
    
    # Filter to show only columns with missing values
    missing_df = missing_df[missing_df['Missing Values'] > 0]
    
    if len(missing_df) > 0:
        st.dataframe(missing_df)
        st.warning("Dataset contains missing values that need to be handled.")
    else:
        st.success("No missing values found in the dataset!")
    
    # Check for duplicates
    st.subheader("Duplicate Records")
    duplicates = df.duplicated().sum()
    
    if duplicates > 0:
        st.warning(f"Found {duplicates} duplicate records in the dataset.")
        if st.button("Remove Duplicates"):
            df = df.drop_duplicates()
            st.success(f"Removed {duplicates} duplicate records. Dataset now has {len(df)} records.")
    else:
        st.success("No duplicate records found!")
    
    # Outlier detection
    st.subheader("Outlier Detection")
    
    # Select numerical columns for outlier analysis
    numerical_cols = ['household_size', 'age_of_respondent']
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Household size outliers using IQR
        Q1 = df['household_size'].quantile(0.25)
        Q3 = df['household_size'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_household = df[(df['household_size'] < lower_bound) | (df['household_size'] > upper_bound)]
        st.write(f"Household Size Outliers (IQR method): {len(outliers_household)}")
        
        # Box plot for household size
        fig = px.box(df, y='household_size', title='Household Size Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Age outliers using IQR
        Q1 = df['age_of_respondent'].quantile(0.25)
        Q3 = df['age_of_respondent'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_age = df[(df['age_of_respondent'] < lower_bound) | (df['age_of_respondent'] > upper_bound)]
        st.write(f"Age Outliers (IQR method): {len(outliers_age)}")
        
        # Box plot for age
        fig = px.box(df, y='age_of_respondent', title='Age Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    # Encoding categorical variables
    st.subheader("Categorical Variables Encoding")
    
    # Show categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    st.write("Categorical columns to be encoded:", categorical_cols)
    
    # Encoding preview
    if st.button("Preview Encoding"):
        # Create a copy for encoding preview
        df_encoded = df.copy()
        
        # Initialize label encoders
        label_encoders = {}
        
        for col in categorical_cols:
            if col != 'uniqueid':  # Skip unique identifier
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                label_encoders[col] = le
        
        st.write("Encoded Dataset Preview (First 10 rows):")
        st.dataframe(df_encoded.head(10))
        
        # Show mapping for one column as example
        example_col = st.selectbox("Select column to see encoding mapping", categorical_cols)
        if example_col in label_encoders:
            classes = label_encoders[example_col].classes_
            encoded_values = label_encoders[example_col].transform(classes)
            mapping_df = pd.DataFrame({
                'Original Value': classes,
                'Encoded Value': encoded_values
            })
            st.write(f"Encoding mapping for {example_col}:")
            st.dataframe(mapping_df)

# Model Training Section
elif app_mode == "Model Training":
    st.header("🤖 Model Training")
    
    # Prepare data for modeling
    st.subheader("Data Preparation for Modeling")
    
    # Create a copy of the dataset
    model_df = df.copy()
    
    # Encode categorical variables
    categorical_cols = model_df.select_dtypes(include=['object']).columns.tolist()
    label_encoders = {}
    
    for col in categorical_cols:
        if col != 'uniqueid':  # Skip unique identifier
            le = LabelEncoder()
            model_df[col] = le.fit_transform(model_df[col].astype(str))
            label_encoders[col] = le
    
    # Define features and target
    feature_cols = [col for col in model_df.columns if col not in ['uniqueid', 'bank_account']]
    X = model_df[feature_cols]
    y = model_df['bank_account']
    
    st.write(f"Features used for modeling: {feature_cols}")
    st.write(f"Target variable: bank_account")
    
    # Train-test split
    test_size = st.slider("Select test set size (%)", 10, 40, 20) / 100
    random_state = st.slider("Select random state", 0, 100, 42)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    st.write(f"Training set size: {X_train.shape[0]} samples")
    st.write(f"Test set size: {X_test.shape[0]} samples")
    
    # Model selection and training
    st.subheader("Model Training")
    
    model_option = st.selectbox("Select a model", 
                               ["Random Forest", "Logistic Regression", "Gradient Boosting"])
    
    if st.button("Train Model"):
        with st.spinner("Training model..."):
            # For demonstration, we'll only implement Random Forest
            # In a real application, you would add other models
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=random_state
            )
            
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            
            # Display results
            st.success(f"Model trained successfully!")
            st.metric("Test Accuracy", f"{accuracy*100:.2f}%")
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                st.subheader("Feature Importance")
                feature_importance = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                fig = px.bar(feature_importance, x='importance', y='feature',
                            title='Feature Importance',
                            orientation='h')
                st.plotly_chart(fig, use_container_width=True)
            
            # Confusion matrix
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            
            fig = px.imshow(cm, 
                           text_auto=True,
                           labels=dict(x="Predicted", y="Actual", color="Count"),
                           x=['No Bank Account', 'Has Bank Account'],
                           y=['No Bank Account', 'Has Bank Account'],
                           title='Confusion Matrix')
            st.plotly_chart(fig, use_container_width=True)
            
            # Classification report
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df)
            
            # Save model for prediction section
            st.session_state['trained_model'] = model
            st.session_state['label_encoders'] = label_encoders
            st.session_state['feature_cols'] = feature_cols

# Make Predictions Section
elif app_mode == "Make Predictions":
    st.header("🔮 Make Predictions")
    
    # Check if model is trained
    if 'trained_model' not in st.session_state:
        st.warning("Please train a model in the 'Model Training' section first.")
        st.stop()
    
    model = st.session_state['trained_model']
    label_encoders = st.session_state['label_encoders']
    feature_cols = st.session_state['feature_cols']
    
    st.subheader("Enter Individual's Information")
    
    # Create input form
    col1, col2 = st.columns(2)
    
    with col1:
        country = st.selectbox("Country", ['Kenya', 'Tanzania', 'Uganda', 'Rwanda'])
        year = st.selectbox("Year", [2016, 2017, 2018])
        location_type = st.selectbox("Location Type", ['Rural', 'Urban'])
        cellphone_access = st.selectbox("Cellphone Access", ['Yes', 'No'])
        household_size = st.slider("Household Size", 1, 20, 4)
    
    with col2:
        age_of_respondent = st.slider("Age of Respondent", 18, 80, 35)
        gender_of_respondent = st.selectbox("Gender", ['Male', 'Female'])
        relationship_with_head = st.selectbox("Relationship with Head", [
            'Head of Household', 'Spouse', 'Child', 'Parent', 
            'Other relative', 'Other non-relatives', 'Dont know'
        ])
        marital_status = st.selectbox("Marital Status", [
            'Married/Living together', 'Divorced/Seperated', 'Widowed', 
            'Single/Never Married', 'Dont know'
        ])
    
    col3, col4 = st.columns(2)
    
    with col3:
        education_level = st.selectbox("Education Level", [
            'No formal education', 'Primary education', 'Secondary education', 
            'Vocational/Specialised training', 'Tertiary education', 'Other/Dont know/RTA'
        ])
    
    with col4:
        job_type = st.selectbox("Job Type", [
            'Farming and Fishing', 'Self employed', 'Formally employed Government', 
            'Formally employed Private', 'Informally employed', 'Remittance Dependent', 
            'Government Dependent', 'Other Income', 'No Income', 'Dont Know/Refuse to answer'
        ])
    
    # Create prediction button
    if st.button("Predict Financial Inclusion"):
        # Create input data frame
        input_data = {
            'country': country,
            'year': year,
            'location_type': location_type,
            'cellphone_access': cellphone_access,
            'household_size': household_size,
            'age_of_respondent': age_of_respondent,
            'gender_of_respondent': gender_of_respondent,
            'relationship_with_head': relationship_with_head,
            'marital_status': marital_status,
            'education_level': education_level,
            'job_type': job_type
        }
        
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables using saved label encoders
        for col in input_df.columns:
            if col in label_encoders:
                # Handle unseen labels
                if input_df[col].iloc[0] in label_encoders[col].classes_:
                    input_df[col] = label_encoders[col].transform([input_df[col].iloc[0]])[0]
                else:
                    # If unseen label, use the most frequent class
                    input_df[col] = 0  # Default to first encoded value
        
        # Ensure all feature columns are present and in correct order
        for col in feature_cols:
            if col not in input_df.columns:
                input_df[col] = 0  # Add missing columns with default value
        
        input_df = input_df[feature_cols]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
        # Display results
        st.subheader("Prediction Result")
        
        if prediction == 1:
            st.success(f"✅ This individual is likely to have a bank account!")
            st.metric("Probability", f"{probability[1]*100:.2f}%")
        else:
            st.error(f"❌ This individual is unlikely to have a bank account.")
            st.metric("Probability of having account", f"{probability[1]*100:.2f}%")
        
        # Show probability distribution
        fig = go.Figure(data=[
            go.Bar(x=['No Bank Account', 'Has Bank Account'], 
                  y=[probability[0]*100, probability[1]*100],
                  marker_color=['#d62728', '#2ca02c'])
        ])
        fig.update_layout(
            title='Prediction Probability Distribution',
            xaxis_title='Outcome',
            yaxis_title='Probability (%)',
            yaxis=dict(range=[0, 100])
        )
        st.plotly_chart(fig, use_container_width=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Financial Inclusion in Africa**  
Predicting bank account ownership based on demographic factors.
""")