import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


data = pd.read_csv("breast_cancer_dataset.csv")

print("Loaded dataset shape:", data.shape)

print("\nMissing values:", data.isna().sum().sum())
print("Duplicate rows:", data.duplicated().sum())

X = data.drop(
    columns=["Target", "Diagnosis"]
)

y = data["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


logistic_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=5000))
])

tree_pipeline = Pipeline([
    ("model", DecisionTreeClassifier(random_state=42))
])

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC())
])


logistic_parameters = {
    "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
    "model__solver": ["liblinear", "lbfgs"],
    "model__class_weight": [None, "balanced"]
}

tree_parameters = {
    "model__max_depth": [2, 3, 5, 8, 10, 15, None],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 5, 10],
    "model__criterion": ["gini", "entropy"],
    "model__class_weight": [None, "balanced"]
}

svm_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    "model__kernel": ["linear", "rbf"],
    "model__class_weight": [None, "balanced"]
}


search_models = {
    "Logistic Regression": (
        logistic_pipeline,
        logistic_parameters
    ),
    "Decision Tree": (
        tree_pipeline,
        tree_parameters
    ),
    "SVM": (
        svm_pipeline,
        svm_parameters
    )
}

trained_models = {}
summary_results = []

for model_name, (pipeline, parameters) in search_models.items():

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=20,
        cv=5,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
        return_train_score=True
    )

    search.fit(X_train, y_train)

    trained_models[model_name] = search

    print(f"\n{model_name}")
    print("Best parameters:", search.best_params_)
    print(
        "Best CV accuracy:",
        round(search.best_score_ * 100, 2),
        "%"
    )

    predictions = search.predict(X_test)

    summary_results.append({
        "Model": model_name,
        "Best Parameters": search.best_params_,
        "CV Accuracy (%)": round(
            search.best_score_ * 100,
            2
        ),
        "Test Accuracy (%)": round(
            accuracy_score(y_test, predictions) * 100,
            2
        ),
        "Precision": round(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        ),
        "Recall": round(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        ),
        "F1-score": round(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        )
    })

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))


results_table = pd.DataFrame(summary_results)

print("\nFinal Pipeline Comparison:")
print(results_table.to_string(index=False))

results_table.to_csv(
    "advanced_pipeline_tuning_results.csv",
    index=False
)

best_model_row = results_table.loc[
    results_table["Test Accuracy (%)"].idxmax()
]

print("\nRecommended model:")
print(best_model_row["Model"])
print(
    "Test accuracy:",
    best_model_row["Test Accuracy (%)"],
    "%"
)

print("\nSaved file:")
print("advanced_pipeline_tuning_results.csv")