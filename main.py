from src.train import train_model
from src.evaluate import evaluate_saved_model
from src.predict import predict_single, predict_proba_single


def main() -> None:
    print("=== TRAIN MODEL ===")
    result = train_model()
    print(f"Accuracy : {result.accuracy:.4f}")
    print(f"Precision: {result.precision:.4f}")
    print(f"Recall   : {result.recall:.4f}")
    print(f"F1-score : {result.f1:.4f}")
    print()

    print("=== EVALUATE MODEL ===")
    evaluate_saved_model()
    print()

    print("=== PREDICT NEW CUSTOMER ===")
    new_customer = {
        "age": 28,
        "monthly_charge": 58.50,
        "tenure_months": 5,
        "contract_type": "monthly",
        "support_calls": 6,
        "is_active": 0,
    }

    prediction = predict_single(new_customer)
    probability = predict_proba_single(new_customer)

    label = "WILL CHURN" if prediction == 1 else "WILL STAY"

    print(f"Prediction       : {prediction} ({label})")
    print(f"Churn probability: {probability:.4f}")


if __name__ == "__main__":
    main()