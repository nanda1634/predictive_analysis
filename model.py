from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def encode_features(df):
    le_gender = LabelEncoder()
    df['Gender'] = le_gender.fit_transform(df['Gender'])

    le_category = LabelEncoder()
    df['ProductCategory'] = le_category.fit_transform(df['ProductCategory'])
    return df

def prepare_features(df):
    features = ['Gender', 'Age', 'AmountSpent', 'ProductCategory']
    X = df[features]
    y = df['PurchaseNext'].astype(int)  # Ensure integer labels
    return X, y

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    return model, X_test, y_test, y_pred

def evaluate_model(y_test, y_pred):
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_
    sns.barplot(x=importances, y=feature_names)
    plt.title('Feature Importances')
    plt.show()
