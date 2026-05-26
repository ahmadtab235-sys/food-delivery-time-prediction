import pandas as pd
import logging 
import sys
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    MinMaxScaler,
    OrdinalEncoder
)
import joblib 
from sklearn import set_config

# Set the transformer output to pandas
set_config(transform_output='pandas')

# Create logger
logger = logging.getLogger("data_preprocessing")
logger.setLevel(logging.INFO)

# Console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# Add handler to logger
logger.addHandler(handler)

# Create a formatter
formatter = logging.Formatter(fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Add formatter to handler
handler.setFormatter(formatter)

# Columns to preprocess in data
num_cols = ["age",
            "ratings",
            "pickup_time_minutes",
            "distance"]

nominal_cat_cols = ['weather',
                    'type_of_order',
                    'type_of_vehicle',
                    "festival",
                    "city_type",
                    "is_weekend",
                    "order_time_of_day"]

ordinal_cat_cols = ["traffic", "distance_type"]

target_col = "time_taken"

# Generate the order for the ordinal encoding
traffic_order = ["low", "medium", "high", "jam"]
distance_type_order = ["short", "medium", "long", "very_long"]


# Load data
def load_data(data_path: Path) -> pd.DataFrame:
    try:
        # FIXED: Removed quotation marks around variable name
        df = pd.read_csv(data_path)
        return df
    except FileNotFoundError:
        logger.error(f"The file to load does not exist at: {data_path}")
        sys.exit(1)  # FIXED: corrected sys.exist to sys.exit


def drop_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    df_dropped = data.dropna()
    logger.info(f"The original dataset with missing values has {data.shape[0]} rows and {data.shape[1]} columns")
    missing_vals = df_dropped.isna().sum().sum()

    if missing_vals > 0:
        raise ValueError("The dataframe still has missing values")
    return df_dropped


def save_transformer(transformer, save_dir: Path, transformer_name: str):
    # Form the save location
    save_location = save_dir / transformer_name
    # Save the transformer
    joblib.dump(value=transformer, filename=save_location)


def train_preprocessor(preprocessor, data: pd.DataFrame):
    preprocessor.fit(data)
    return preprocessor


def perform_transformation(preprocessor, data: pd.DataFrame):
    transform_data = preprocessor.transform(data)
    return transform_data


def save_data(data: pd.DataFrame, save_path: Path) -> None:
    data.to_csv(save_path, index=False)


def make_X_and_y(data: pd.DataFrame, target_column: str):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return X, y


def join_X_and_y(X: pd.DataFrame, y: pd.Series):
    # Join based on indexes
    joined_df = X.join(y, how='inner')
    return joined_df


if __name__ == "__main__":
    # Dynamically find the project root path
    root_path = Path(__file__).resolve().parent.parent.parent
    
    # Data load paths
    train_data_path = root_path / "data" / "interim" / "train.csv"
    test_data_path = root_path / "data" / "interim" / "test.csv"

    # Save data directory
    save_data_dir = root_path / "data" / "processed"
    save_data_dir.mkdir(exist_ok=True, parents=True)

    # Filenames for train and test transformed save path
    train_trans_filename = "train_trans.csv"
    test_trans_filename = "test_trans.csv"

    # Save paths for transformed train and test 
    save_train_trans_path = save_data_dir / train_trans_filename
    save_test_trans_path = save_data_dir / test_trans_filename

    # Initialize ColumnTransformer pipeline
    preprocessor = ColumnTransformer(transformers=[
        ("scale", MinMaxScaler(), num_cols),
        ("nominal_encode", OneHotEncoder(drop="first",
                                         handle_unknown="ignore",
                                         sparse_output=False,
                                         ), nominal_cat_cols),
        ("ordinal_encode", OrdinalEncoder(categories=[traffic_order,
                                                      distance_type_order],
                                          encoded_missing_value=-999,
                                          handle_unknown="use_encoded_value",
                                          unknown_value=-1), ordinal_cat_cols)],
                                    remainder="passthrough",
                                    n_jobs=-1,
                                    verbose_feature_names_out=False)

    # Load the train and test data with missing values dropped
    train_df = drop_missing_values(load_data(data_path=train_data_path))
    logger.info("Train data loaded successfully")
    test_df = drop_missing_values(load_data(data_path=test_data_path))
    logger.info("Test data loaded successfully")

    # Split the train and test data into features (X) and targets (y)
    X_train, y_train = make_X_and_y(data=train_df, target_column=target_col)
    X_test, y_test = make_X_and_y(data=test_df, target_column=target_col)
    logger.info("Data splitting completed")

    # Fit the preprocessor on X_train only
    train_preprocessor(preprocessor=preprocessor, data=X_train)
    logger.info("Preprocessor is trained")

    # Transform the data
    X_train_trans = perform_transformation(preprocessor=preprocessor, data=X_train)
    logger.info("Train data is transformed")
    X_test_trans = perform_transformation(preprocessor=preprocessor, data=X_test)
    logger.info("Test data is transformed")

    # Join back X and y components
    train_trans_df = join_X_and_y(X_train_trans, y_train)
    test_train_df = join_X_and_y(X_test_trans, y_test)
    logger.info("Datasets joined")

    # Save the transformed data
    data_subsets = [train_trans_df, test_train_df]
    data_paths = [save_train_trans_path, save_test_trans_path]
    filename_list = [train_trans_filename, test_trans_filename]
    
    # FIXED: Replaced brackets [] with parentheses () around zip, fixed inner f-string quotes
    for filename, path, data in zip(filename_list, data_paths, data_subsets):
        save_data(data=data, save_path=path)
        logger.info(f"{filename.replace('.csv', '')} data saved to location")

    # Transformer filename
    transformer_filename = "preprocessor.joblib"

    # Directory to save transformers
    transformer_save_dir = root_path / "models"
    transformer_save_dir.mkdir(exist_ok=True)

    # Save the preprocessor pipeline to storage location
    save_transformer(transformer=preprocessor,
                     save_dir=transformer_save_dir,
                     transformer_name=transformer_filename)
    
    # FIXED: Changed logger.into to logger.info
    logger.info("Preprocessor saved to location")