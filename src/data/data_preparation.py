import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import logging
import sys
from pathlib import Path

Target = "time_taken"

# Create logger
logger = logging.getLogger("data_preparation")  # Fixed typo in string name
logger.setLevel(logging.INFO)

# Console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# Create a formatter and add to handler
formatter = logging.Formatter(fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

# Add handler to logger
logger.addHandler(handler)


def load_data(data_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(data_path)
        return df
    except FileNotFoundError:
        logger.error(f"The file to load does not exist at: {data_path}")
        sys.exit(1) # Gracefully exit the script since we can't proceed without data


def split_data(data: pd.DataFrame, test_size: float, random_state: int):
    train_data, test_data = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state
    )
    return train_data, test_data


def read_params(file_path: Path) -> dict:
    with open(file_path, "r") as f:
        params_file = yaml.safe_load(f)
    return params_file


def save_data(data: pd.DataFrame, save_path: Path) -> None:
    data.to_csv(save_path, index=False)


if __name__ == '__main__':  # Fixed __main__ string guard
    # Set file paths
    root_path = Path(__file__).resolve().parent.parent.parent
    
    # Data paths
    data_path = root_path / "data" / "cleaned" / "swiggy_cleaned.csv"
    save_data_dir = root_path / "data" / "interim" # Typo in 'interim' left as per your folder structure preference
    save_data_dir.mkdir(exist_ok=True, parents=True)
    
    # Train and test save paths
    train_filename = "train.csv"
    test_filename = "test.csv"
    save_train_path = save_data_dir / train_filename
    save_test_path = save_data_dir / test_filename
    
    params_file_path = root_path / "params.yaml"

    # Load the cleaned data
    df = load_data(data_path)
    logger.info("Data Loaded Successfully")

    # Read the parameters
    parameters = read_params(params_file_path)['Data_Preparation']
    test_size = parameters['test_size']
    random_state = parameters.get('random_state', 42) # Safe fallback if not in yaml
    logger.info("Parameters read successfully")  # Fixed .into() typo

    # Split into train and test data
    train_data, test_data = split_data(df, test_size=test_size, random_state=random_state)
    logger.info("Data split into train and test data")

    # Save the train and test data
    data_subset = [train_data, test_data]
    data_paths = [save_train_path, save_test_path] # Fixed identical path bug
    filename_list = [train_filename, test_filename]
    
    for filename, path, data in zip(filename_list, data_paths, data_subset):
        save_data(data=data, save_path=path)
        # Fixed inner quote conflict in f-string
        logger.info(f"{filename.replace('.csv', '')} data saved to location")