import mlflow
import mlflow.sklearn
import joblib

mlflow.set_tracking_uri("file:./mlruns")

MODEL_NAME = "BreastCancerClassifier"
MODEL_ALIAS = "champion"

model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

print(f"Loading model from MLflow URI: {model_uri}")

sk_model = mlflow.sklearn.load_model(model_uri)

joblib.dump(sk_model, "model.pkl")

print("Saved model.pkl")