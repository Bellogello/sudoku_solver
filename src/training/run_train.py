import argparse
import yaml
from src.training.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Recursive Sudoku Transformer")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train(cfg)


if __name__ == "__main__":
    main()