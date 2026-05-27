import pandas as pd
import yaml
import joblib
import logging
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import PowerTransformer
from lightgbm import LGBMRegressor
from pathlib import Path
import sys

# Create a logger
logger = logging.getLogger("model_training")
logger.setLevel(logging.INFO)

# Console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# FIXED: Changed logging.INFO to handler object
logger.addHandler(handler)

# Create a formatter and add to handler
formatter = logging.Formatter(fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)


def load_data(data_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(data_path)
        return df
    except FileNotFoundError:
        logger.error("The file to load does not exist")
        sys.exit(1)


def read_params(file_path: Path) -> dict:
    with open(file_path, "r") as f:
        params_file = yaml.safe_load(f)
    return params_file


def save_model(model, save_dir: Path, model_name: str):
    save_location = save_dir / model_name
    joblib.dump(value=model, filename=save_location)


def save_transformer(transformer, save_dir: Path, transformer_name: str):
    save_location = save_dir / transformer_name
    joblib.dump(transformer, save_location)


def train_model(model, X_train: pd.DataFrame, y_train: pd.Series):
    model.fit(X_train, y_train)
    return model


Target = "time_taken"

def make_X_and_y(data: pd.DataFrame, target_column: str):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return X, y


if __name__ == "__main__":
    # Root path determination
    root_path = Path(__file__).resolve().parent.parent.parent
    
    # Train data load path
    data_path = root_path / "data" / "processed" / "train_trans.csv"
    
    # Parameters file path
    params_file_path = root_path / "params.yaml"

    # Load training data
    training_data = load_data(data_path)
    logger.info("Training Data read successfully")  # FIXED: Typos in string

    # Split the data into features (X) and target (y)
    X_train, y_train = make_X_and_y(training_data, Target)
    logger.info("Training features and target split successfully")

    # Read the model parameters
    model_params = read_params(params_file_path)['Train']
    logger.info("Model parameters read successfully")

    # Extract LightGBM specific hyper-parameters
    lgbm_params = model_params['LightGBM']
    logger.info("LightGBM parameters parsed")
    
    # Instantiate the estimator
    lgbm = LGBMRegressor(**lgbm_params)
    logger.info("Built LightGBM baseline model")

    # Instantiate Target PowerTransformer (Box-Cox / Yeo-Johnson)
    power_transformer = PowerTransformer()
    logger.info("Target Transformer instance built")

    # Wrap the model and target transformer inside a meta-regressor wrapper
    model = TransformedTargetRegressor(regressor=lgbm,
                                       transformer=power_transformer)
    logger.info("Meta-regressor pipeline wrapper initialized")

    # Fit the encapsulated model pipeline on training arrays
    train_model(model, X_train, y_train)
    logger.info("Model training completed successfully")

    # Setup directories for model persistence exports
    model_save_dir = root_path / "models"
    model_save_dir.mkdir(exist_ok=True, parents=True)

    # Extract fully trained sub-components from meta-wrapper
    lgbm_model = model.regressor_
    transformer = model.transformer_

    # 1. Save the overarching meta-wrapper object (Full Inference Model Pipeline)
    model_filename = "model.joblib"
    save_model(model=model,
               save_dir=model_save_dir,
               model_name=model_filename)
    logger.info("Trained pipeline meta-wrapper saved to location")

    # 2. Save the raw underlying LightGBM Regressor weight metrics
    lgbm_filename = "lgbm_regressor.joblib"
    save_model(model=lgbm_model,
               save_dir=model_save_dir,
               model_name=lgbm_filename)
    logger.info("Trained LightGBM base weights saved to location")

    # 3. Save the isolated Target PowerTransformer object
    transformer_filename = "power_transformer.joblib"
    save_transformer(transformer=transformer, 
                     save_dir=model_save_dir, 
                     transformer_name=transformer_filename)
    logger.info("Target PowerTransformer parameters saved to location")