"""Run the benchmark entry point for the Retina normalization project."""

from experiment_setup.run_experiments import run_experiment
from model_functions.model_loader import load_models
from utility_functions.parser import parse_args


def main() -> None:
    """Run the benchmark workflow for the selected models."""
    args = parse_args()
    families = args.families if args.families else None
    models = args.models if args.models else None
    custom_models = args.custom_models if args.custom_models else None
    loaded_models = load_models(
        models=models,
        families=families,
        custom_models=custom_models,
    )

    run_experiment(
        models=loaded_models,
        output_dir=args.output_dir,
        epochs=args.epochs,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        max_train_samples=None if args.full else args.max_train_samples,
        max_test_samples=None if args.full else args.max_test_samples,
    )


if __name__ == "__main__":
    main()
