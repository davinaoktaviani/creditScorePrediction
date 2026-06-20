from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import OneHotEncoder


class PipelinePreprocessor:

    def __init__(
        self,
        num_cols,
        cat_cols
    ):

        self.num_cols = num_cols

        self.cat_cols = cat_cols

    def build(self):

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    )
                )
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    numeric_pipeline,
                    self.num_cols
                ),
                (
                    "cat",
                    categorical_pipeline,
                    self.cat_cols
                )
            ]
        )

        return preprocessor