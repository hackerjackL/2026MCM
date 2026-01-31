import yaml
import os

def load_config(config_path):
    """
    Loads configuration from a YAML file.
    """
    if not os.path.exists(config_path):
        # Fallback to default config if file not found
        return {
            "battery": {
                "nominal_capacity_mah": 2900,
                "voltage_nominal": 3.6
            }
        }
        
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config
