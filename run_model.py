from data_preprocessing import load_data, preprocess_data
from model import encode_features, prepare_features, train_model, evaluate_model, plot_feature_importance

def main():
    data_path = 'customer_data.csv'
    df = load_data(data_path)
    df = preprocess_data(df)
    df = encode_features(df)
    X, y = prepare_features(df)

    model, X_test, y_test, y_pred = train_model(X, y)
    evaluate_model(y_test, y_pred)
    plot_feature_importance(model, ['Gender', 'Age', 'AmountSpent', 'ProductCategory'])

if __name__ == '__main__':
    main()
