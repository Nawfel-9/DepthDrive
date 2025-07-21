from src.utils.config_loader import load_config
from src.application import DrivingAssistant # Import the new main class

def main():
    """
    The main entry point for the application.
    """
    try:
        # 1. Load the master configuration file
        config = load_config('configs/main_config.yaml')
        
        # 2. Create an instance of the main application class
        app = DrivingAssistant(config)
        
        # 3. Start the application loop
        app.run()

    except FileNotFoundError:
        print("Error: The configuration file 'configs/main_config.yaml' was not found.")
    except Exception as e:
        print(f"An unexpected error occurred during execution: {e}")

if __name__ == '__main__':
    main()