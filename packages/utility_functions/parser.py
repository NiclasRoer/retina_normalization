"""Parse command-line arguments for the benchmark entry point."""

import argparse


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the benchmark script.

    Args:
        None: This function does not accept direct parameters.

    Returns:
        argparse.Namespace: The parsed command-line arguments.

    Raises:
        None: This function does not raise custom exceptions.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark pretrained image classification models on CIFAR-10."
    )

    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help=(
            "Specify the model(s) to benchmark. Can be specified multiple "
            "times for multiple models."
        ),
    )
    parser.add_argument(
        "--family",
        action="append",
        dest="families",
        help=(
            "Architecture family to inspect/evaluate. Can be specified "
            "multiple times for multiple families."
        ),
    )
    parser.add_argument(
        "--dataset",
        default="CIFAR10",
        help="Name of the dataset class in torchvision.datasets.",
    )
    parser.add_argument(
        "--custom-model",
        action="append",
        dest="custom_models",
        help="Custom model name to benchmark. Can be specified multiple times.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed fpr head init, batch order and dropout.",
        )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=1024,
        help="Cap on training samples (smoke-test default)"
        )
    parser.add_argument(
        "--max_test_samples",
        type=int,
        default=256,
        help="Cap on test samples (smoke-test default)"
        )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the complete train and test splits, ignoring the sample caps.",
        )
    parser.add_argument("--output_dir", default="./reports", help="Directory for experiment reports."
    )

    return parser.parse_args()
