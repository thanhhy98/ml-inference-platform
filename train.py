import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("week7-iris")

max_depth = 2
with mlflow.start_run(run_name=f"depth-{max_depth}") as run:
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_val, y_val)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("validation_accuracy", accuracy)
    mlflow.sklearn.log_model(
        model,
        name="model",
        serialization_format="skops",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
        input_example=X_train[:3],
    )
    print(f"Run ID: {run.info.run_id}")
    print(f"Validation accuracy: {accuracy:.2%}")