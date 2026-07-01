from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier


def main() -> None:
    exp_dir = Path(__file__).resolve().parent
    root_dir = exp_dir.parent.parent
    data_dir = root_dir / "data"
    output_dir = exp_dir / "submission"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    sample_path = data_dir / "sample_submission.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sample_df = pd.read_csv(sample_path)

    target_col = "health_condition"
    id_col = "id"

    y = train_df[target_col]
    X = train_df.drop(columns=[target_col])
    X_test = test_df.copy()

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    numeric_preprocess = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_preprocess = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_preprocess, numeric_cols),
            ("cat", categorical_preprocess, categorical_cols),
        ]
    )

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    clf.fit(X, y_encoded)
    pred_encoded = clf.predict(X_test)
    pred_labels = label_encoder.inverse_transform(pred_encoded.astype(int))

    submission_df = sample_df.copy()
    submission_df[id_col] = test_df[id_col].values
    submission_df[target_col] = pred_labels

    out_path = output_dir / "submission_exp001_xgboost.csv"
    submission_df.to_csv(out_path, index=False)

    print(f"Saved: {out_path}")
    print(submission_df.head())


if __name__ == "__main__":
    main()
