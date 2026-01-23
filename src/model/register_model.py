# src/model/register_model.py

import json
import mlflow
import logging
import os

# ==============================
# OPTIONAL: ClearML integration
# ==============================
try:
    from clearml import Task
    CLEARML_AVAILABLE = True
except ImportError:
    CLEARML_AVAILABLE = False


# ==============================
# MLflow Configuration (LOCAL)
# ==============================
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("dvc-pipeline-runs")


# ==============================
# Logging configuration
# ==============================
logger = logging.getLogger('model_registration')
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

file_handler = logging.FileHandler('model_registration_errors.log')
file_handler.setLevel(logging.ERROR)

formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# ==============================
# Utility Functions
# ==============================
def load_model_info(file_path: str) -> dict:
    """Load model run information saved during evaluation stage."""
    try:
        with open(file_path, 'r') as file:
            model_info = json.load(file)

        logger.debug("Model info loaded from %s", file_path)
        return model_info

    except FileNotFoundError:
        logger.error("Model info file not found: %s", file_path)
        raise
    except Exception as e:
        logger.error("Error loading model info: %s", e)
        raise


def register_model(model_name: str, model_info: dict):
    """
    Register model in MLflow Model Registry
    and transition it to Staging.
    """
    try:
        model_uri = f"runs:/{model_info['run_id']}/{model_info['model_path']}"
        logger.debug("Registering model from URI: %s", model_uri)

        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=model_name
        )

        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging",
            archive_existing_versions=True
        )

        logger.info(
            "Model '%s' version %s registered and moved to Staging",
            model_name,
            model_version.version
        )

    except Exception as e:
        logger.error("Model registration failed: %s", e)
        raise


# ==============================
# Main
# ==============================
def main():
    try:
        # Initialize ClearML task (optional)
        if CLEARML_AVAILABLE:
            task = Task.init(
                project_name="Sentiment-Analysis-DVC",
                task_name="Model Registration",
                task_type=Task.TaskTypes.inference
            )
            logger.debug("ClearML task initialized")

        model_info_path = "experiment_info.json"
        model_info = load_model_info(model_info_path)

        model_name = "yt_chrome_plugin_model"

        register_model(model_name, model_info)

        logger.info("Model registration completed successfully")

    except Exception as e:
        logger.error("Model registration pipeline failed: %s", e)
        print(f"Error: {e}")


if __name__ == "__main__":
    main()