import argparse

from .workflow import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a saved model on Cardini skeleton masks.")
    parser.add_argument("--config", default="fine_tuning.yaml")
    args = parser.parse_args()
    print(f"Fine-tuning results: {run(args.config)}")


if __name__ == "__main__":
    main()
