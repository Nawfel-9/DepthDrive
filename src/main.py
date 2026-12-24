import yaml

from src.application import DrivingAssistant


def main():
    with open("configs/main_config.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    DrivingAssistant(config).run()


if __name__ == "__main__":
    main()
