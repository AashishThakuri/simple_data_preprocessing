import pandas as pd

# Titanic Data Preprocessing & Analysis

# 1. Load the Dataset
# We start by reading the raw CSV file into a pandas DataFrame.
try:
    df = pd.read_csv("titanic.csv")
    print("Step 1: Data Loaded Successfully")
    print(f" - Rows: {df.shape[0]}, Columns: {df.shape[1]}")
except FileNotFoundError:
    # Fallback for demonstration if file doesn't exist locally
    print("Step 1: Warning - 'titanic.csv' not found. Creating dummy data for demonstration.")
    data = {
        'PassengerId': range(1, 11),
        'Survived': [0, 1, 1, 1, 0, 0, 0, 1, 1, 0],
        'Pclass': [3, 1, 3, 1, 3, 1, 3, 2, 2, 3],
        'Name': ["Braund, Mr. Owen Harris", "Cumings, Mrs. John Bradley (Florence Briggs Thayer)", 
                 "Heikkinen, Miss. Laina", "Futrelle, Mrs. Jacques Heath (Lily May Peel)", 
                 "Allen, Mr. William Henry", "Moran, Mr. James", "McCarthy, Mr. Timothy J", 
                 "Palsson, Master. Gosta Leonard", "Johnson, Mrs. Oscar W (Elisabeth Vilhelmina Berg)", 
                 "Nasser, Mrs. Nicholas (Adele Achem)"],
        'Sex': ['male', 'female', 'female', 'female', 'male', 'male', 'male', 'male', 'female', 'female'],
        'Age': [22, 38, 26, 35, 35, None, 54, 2, 27, 14],
        'SibSp': [1, 1, 0, 1, 0, 0, 0, 3, 0, 1],
        'Parch': [0, 0, 0, 0, 0, 0, 0, 1, 2, 0],
        'Ticket': ['A/5 21171', 'PC 17599', 'STON/O2. 3101282', '113803', '373450', '330877', '17463', '349909', '347742', '237736'],
        'Fare': [7.25, 71.28, 7.92, 53.1, 8.05, 8.46, 51.86, 21.07, 11.13, 30.07],
        'Cabin': [None, 'C85', None, 'C123', None, None, 'E46', None, None, None],
        'Embarked': ['S', 'C', 'S', 'S', 'S', 'Q', 'S', 'S', 'S', 'C']
    }
    df = pd.DataFrame(data)

# 2. Initial Inspection
# Check for missing values before we start cleaning
print("\nStep 2: Initial Check for Missing Values")
print(df.isnull().sum())

# 2.1 Summary Statistics (Before Imputation)
# detailed statistics to decide whether to use mean or median.
# For example, if mean and median are far apart, there are likely outliers.
print("\nStep 2.1: Summary Statistics (Before Cleaning)")
print(df.describe())


# 3. Data Cleaning

print("\nStep 3: Starting Data Cleaning...")

# --- A. Handling Missing 'Age' ---
# Age is important. We fill missing values with the median age.
# The median is robust against outliers (extremely old or young people).
if 'Age' in df.columns:
    median_age = df['Age'].median()
    df['Age'] = df['Age'].fillna(median_age)
    print(f" - Filled missing 'Age' with median: {median_age}")

# --- B. Handling Missing 'Embarked' ---
# 'Embarked' is categorical. We fill missing values with the most common port (mode).
if 'Embarked' in df.columns:
    most_common_port = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(most_common_port)
    print(f" - Filled missing 'Embarked' with mode: {most_common_port}")

# --- C. Handling Missing 'Fare' ---
# Fare is numerical. We fill with the median, just in case.
if 'Fare' in df.columns:
    median_fare = df['Fare'].median()
    df['Fare'] = df['Fare'].fillna(median_fare)
    print(f" - Filled missing 'Fare' with median: {median_fare}")

# --- D. Handling Missing 'Cabin' ---
# 'Cabin' has many missing values. Instead of guessing, we label them 'Unknown'.
if 'Cabin' in df.columns:
    df['Cabin'] = df['Cabin'].fillna('Unknown')
    print(" - Filled missing 'Cabin' with 'Unknown'")

# --- E. Remove Duplicates ---
# We check for and remove any rows that are exact duplicates.
initial_rows = df.shape[0]
df.drop_duplicates(inplace=True)
dropped_rows = initial_rows - df.shape[0]
print(f" - Dropped {dropped_rows} duplicate rows")


# 4. Feature Engineering 
# We create new features to improve model performance.
# Combining 'SibSp' and 'Parch' gives us total family size.
print("\nStep 4: Feature Engineering")
if 'SibSp' in df.columns and 'Parch' in df.columns:
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    print(" - Created new column: 'FamilySize' (SibSp + Parch + 1)")


# 5. String Manipulation
# The assignment asks to "split first name and last name".
# The 'Name' column format is usually: "Lastname, Title. Firstname"
print("\nStep 5: String Manipulation")
if 'Name' in df.columns:
    # Extracting the Title (e.g., Mr, Mrs) using regex
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # Splitting Name to get LastName (everything before the comma)
    df['LastName'] = df['Name'].apply(lambda x: x.split(',')[0])
    
    # Splitting Name to get FirstName (everything after the dot)
    # This is a bit complex due to the title, but helps meet requirements
    df['FirstName'] = df['Name'].apply(lambda x: x.split('.')[1].strip() if '.' in x else x)
    
    print(" - Created columns: 'Title', 'LastName', 'FirstName'")


# 6. Categorical Encoding
# Machine learning models require numerical input.
# We perform Label Encoding for binary vars and One-Hot Encoding for multi-class vars.
print("\nStep 6: Categorical Encoding")

# Label Encoding for Sex
if 'Sex' in df.columns:
    df['Sex_Code'] = df['Sex'].map({'male': 0, 'female': 1})
    print(" - Label Encoded 'Sex' -> 'Sex_Code' (0=male, 1=female)")

# One-Hot Encoding for Embarked
# This creates new columns like Embarked_C, Embarked_Q, Embarked_S
if 'Embarked' in df.columns:
    df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked', drop_first=False)
    print(" - One-Hot Encoded 'Embarked' column")


# 7. Outlier Detection (New Requirement)
# We handle extreme values that could skew analysis.
# We cap 'Fare' at the 99th percentile.
print("\nStep 7: Outlier Detection")
if 'Fare' in df.columns:
    upper_limit = df['Fare'].quantile(0.99)
    df.loc[df['Fare'] > upper_limit, 'Fare'] = upper_limit
    print(f" - Capped 'Fare' outliers above {upper_limit:.2f}")


# 8. Final Data Verification (Previously Step 4)
# Ensure no missing values remain.
print("\nStep 8: Final Check for Missing Values")
print(df.isnull().sum())


# 9. Insights & EDA (Exploratory Data Analysis) (Previously Step 5)
print("\nStep 9: Key Insights from Data")

# Insight I: Survival Rate by Gender
# Understanding if gender played a role in survival.
if 'Sex' in df.columns and 'Survived' in df.columns:
    print("\n--- Survival Rate by Gender ---")
    print(df.groupby('Sex')['Survived'].mean())

# Insight II: Survival Rate by Passenger Class
# Understanding if socio-economic status played a role.
if 'Pclass' in df.columns and 'Survived' in df.columns:
    print("\n--- Survival Rate by Class (1 = Highest) ---")
    print(df.groupby('Pclass')['Survived'].mean())

# Insight III: Pivot Table (Class vs Gender)
# Combining both factors to see the interaction.
if 'Pclass' in df.columns and 'Survived' in df.columns and 'Sex' in df.columns:
    print("\n--- Survival Rate by Class and Gender ---")
    pivot = pd.pivot_table(df, values='Survived', index='Pclass', columns='Sex', aggfunc='mean')
    print(pivot)


# 10. Save Cleaned Data (Previously Step 6)
# Save the clean dataframe to a new CSV file for future use.
# Using a generic name for portability
output_path = "titanic_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"\nStep 10: Cleaned dataset saved to: {output_path}")