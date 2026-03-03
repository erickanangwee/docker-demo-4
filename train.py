import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

mlflow.set_experiment("breast_cancer_experiment")


def main():
    data = load_breast_cancer()
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        print(f"Accuracy: {acc:.4f}")

        # Log test accuracy metric
        mlflow.log_metric("accuracy", acc)

        # Log and register model in the MLflow Model Registry
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name="BreastCancerClassifier"
        )

        print(f"Run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
    