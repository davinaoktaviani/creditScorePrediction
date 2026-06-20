import mlflow
import pandas as pd

from src.data.loader import DataLoader
from src.features.pipeline_preprocessor import PipelinePreprocessor
from src.pipelines.sklearn_pipeline import CreditScorePipeline
from src.models.train import Trainer
from src.models.evaluate import Evaluator

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def main():

    loader = DataLoader()

    df = loader.load_data()

    X_train, X_test, y_train, y_test = (
        loader.split_data(df)
    )

    num_cols = X_train.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    cat_cols = X_train.select_dtypes(
        include=["object"]
    ).columns.tolist()

    preprocessor = (
        PipelinePreprocessor(
            num_cols,
            cat_cols
        ).build()
    )

    models = {
        "LogisticRegression":
            LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

        "DecisionTree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "RandomForest":
            RandomForestClassifier(
                n_estimators=200,
                random_state=42
            )
    }

    trainer = Trainer()

    evaluator = Evaluator()

    results_list = []

    for name, model in models.items():

        print(f"\n{'='*60}")
        print(f"Training model: {name}")
        print(f"{'='*60}")

        pipeline = (
            CreditScorePipeline(
                preprocessor,
                model
            ).build()
        )

        print(
            "Model di pipeline:",
            type(
                pipeline.named_steps["model"]
            ).__name__
        )

        trained_model, run_id = (
            trainer.train(
                pipeline,
                X_train,
                y_train,
                run_name=name
            )
        )

        metrics = (
            evaluator.evaluate(
                trained_model,
                X_test,
                y_test
            )
        )

        metrics["model"] = name
        metrics["run_id"] = run_id

        results_list.append(
            metrics
        )

    results_df = pd.DataFrame(
        results_list
    )

    results_df = results_df.sort_values(
        by="accuracy",
        ascending=False
    )

    print("\n")
    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(results_df)

    best_model = results_df.iloc[0]

    print("\n")
    print("=" * 60)
    print("BEST MODEL")
    print("=" * 60)

    print(best_model)

if __name__ == "__main__":
    main()