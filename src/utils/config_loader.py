# In: src/utils/config_loader.py

import yaml

def load_config(config_path):
    """
    Loads a configuration from a YAML file.

    We keep this in a separate file so that if we ever need to load
    configs in multiple places, we can reuse this function without
    rewriting code.

    Args:
        config_path (str): The path to the .yaml file.

    Returns:
        A dictionary containing the parameters from the file.
    """
    # 'with open' ensures the file is properly closed even if errors occur
    with open(config_path, 'r') as file:
        # yaml.safe_load is used to parse the file into a Python dictionary
        config = yaml.safe_load(file)
    return config