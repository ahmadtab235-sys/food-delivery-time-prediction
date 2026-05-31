import mlflow
import dagshub
import json
from pathlib import Path
from mlflow import MlflowClient
import logging

# ---------------- Logging Setup ----------------
logger = logging.getLogger("register_model")
logger.setLevel(logging.INFO)

# console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# formatter
formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)

# add handler to logger
logger.addHandler(handler)

# ---------------- DagsHub + MLflow Setup ----------------
dagshub.init(
    repo_owner="ahmadtab235",
    repo_name="food-delivery-time-prediction",
    mlflow=True,
)

mlflow.set_tracking_uri(
    "https://dagshub.com/ahmadtab235/food-delivery-time-prediction.mlflow"
)

# ---------------- Utility Function ----------------
def load_model_information(file_path):
    with open(file_path) as f:
        run_info = json.load(f)
    return run_info

# ---------------- Main Script ----------------
if __name__ == "__main__":
    try:
        root_path = Path(__file__).parent.parent.parent
        run_info_path = root_path / "run_information.json"

        run_info = load_model_information(run_info_path)

        run_id = run_info["run_id"]
        model_name = run_info["model_name"]

        model_registry_path = f"runs:/{run_id}/{model_name}"

        # Register the model
        model_version = mlflow.register_model(
            model_uri=model_registry_path,
            name=model_name,
        )

        # Get model version details
        registered_model_version = model_version.version
        registered_model_name = model_version.name

        logger.info(
            f"The latest model version in model registry is {registered_model_version}"
        )

        # Transition to staging
        client = MlflowClient()
        client.transition_model_version_stage(
            name=registered_model_name,
            version=registered_model_version,  # ✅ fixed
            stage="Staging",
        )

        logger.info("Model pushed to staging stage")

    except Exception as e:
        logger.error(f"Error occurred during model registration: {e}")
