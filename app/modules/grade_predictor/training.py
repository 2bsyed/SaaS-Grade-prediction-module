import pandas as pd
from catboost import CatBoostRegressor
import os

# Mapping from CSV headers to Schema fields (Snake Case)
COLUMN_MAPPING = {
    'University Admission year': 'admission_year',
    'Gender': 'gender',
    'Age': 'age',
    'H.S.C passing year': 'hsc_passing_year',
    'Program': 'program',
    'Current Semester': 'current_semester',
    'Do you have meritorious scholarship ?': 'has_scholarship',
    'Do you use University transportation?': 'uses_transportation',
    'How many hour do you study daily?': 'study_hours_daily',
    'How many times do you seat for study in a day?': 'study_sessions_daily',
    'What is your preferable learning mode?': 'learning_mode',
    'Do you use smart phone?': 'uses_smartphone',
    'Do you have personal Computer?': 'has_pc',
    'How many hour do you spent daily in social media?': 'social_media_hours_daily',
    'Status of your English language proficiency': 'english_proficiency',
    'Average attendance on class': 'average_attendance',
    'Did you ever fall in probation?': 'fallen_in_probation',
    'Did you ever got suspension?': 'got_suspension',
    'Do you attend in teacher consultancy for any kind of academical problems?': 'attends_consultancy',
    'What are the skills do you have ?': 'skills',
    'How many hour do you spent daily on your skill development?': 'skill_development_hours_daily',
    'What is you interested area?': 'interested_area',
    'What is your relationship status?': 'relationship_status',
    'Are you engaged with any co-curriculum activities?': 'engaged_co_curricular',
    'With whom you are living with?': 'living_with',
    'Do you have any health issues?': 'has_health_issues',
    'What was your previous SGPA?': 'previous_sgpa', # Target
    'Do you have any physical disabilities?': 'has_physical_disabilities',
    'What is your current CGPA?': 'current_cgpa',
    'How many Credit did you have completed?': 'credits_completed',
    'What is your monthly family income?': 'monthly_family_income'
}

def preprocess_attendance(value):
    if isinstance(value, str):
        if '-' in value:
            try:
                start, end = value.split('-')
                return (float(start) + float(end)) / 2
            except ValueError:
                return 0.0
        try:
            return float(value)
        except ValueError:
            return 0.0
    return float(value) if value else 0.0

def train_model(data_path: str = "Students_Performance_data_set.csv", model_path: str = "grade_predictor.cbm"):
    if not os.path.exists(data_path):
        print(f"Error: Data file {data_path} not found.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # Rename columns
    df.rename(columns=COLUMN_MAPPING, inplace=True)
    
    # Preprocessing
    print("Preprocessing data...")
    
    # Attendance
    df['average_attendance'] = df['average_attendance'].apply(preprocess_attendance)
    
    # Impute Missing Values
    # Numericals -> Median
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in numerical_cols:
        df[col] = df[col].fillna(df[col].median())
        
    # Categoricals -> Mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col != 'previous_sgpa': # Skip target if it were object (it's float usually)
            df[col] = df[col].fillna(df[col].mode()[0])

    # Define Target and Features
    target_col = 'previous_sgpa'
    if target_col not in df.columns:
        print(f"Error: Target column {target_col} not found.")
        return

    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Identify Categorical Features for CatBoost
    cat_features = [col for col in X.columns if X[col].dtype == 'object']
    
    print(f"Training CatBoostRegressor with {len(X)} samples and {len(X.columns)} features...")
    print(f"Categorical features: {cat_features}")
    
    model = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.1, loss_function='RMSE', verbose=100)
    model.fit(X, y, cat_features=cat_features)
    
    print(f"Saving model to {model_path}...")
    model.save_model(model_path)
    print("Done.")

if __name__ == "__main__":
    train_model()
