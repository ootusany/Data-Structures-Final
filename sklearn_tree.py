import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from decision_tree import (
    DecisionTree,
    build_tree,
    calculate_accuracy,
    evaluate_predictions
)

def prepare_features(patients):

    # Store the actual risk labels
    target = patients["Risk_Label"]

    # Remove columns that should not be used for prediction
    features = patients.drop(
        columns=["Patient_ID", "Gender", "Risk_Label"]
    )

    return features, target

def build_sklearn_tree():

    # Convert categorical ICD codes into numerical columns
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "diagnosis",
                OneHotEncoder(handle_unknown="ignore"),
                ["icd_codes"]
            )
        ],
        remainder="passthrough"
    )

    # Construct the decision tree classifier
    classifier = DecisionTreeClassifier(
        criterion="gini",
        max_depth=9,
        max_leaf_nodes=49,
        random_state=42
    )

    # Combine preprocessing and classification
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    return model

def main():

    # Load synthetic patient records
    patients = pd.read_csv("patients_data.csv")

    # Use the same dataset split as our custom tree
    development_data, test_data = train_test_split(
        patients,
        test_size=0.2,
        random_state=42,
        stratify=patients["Risk_Label"]
    )

    # Separate features and target labels
    X_train, y_train = prepare_features(development_data)

    X_test, y_test = prepare_features(test_data)

    # =====================================
    # Custom decision tree
    # =====================================

    custom_tree = DecisionTree(build_tree())

    # Generate predictions on the test dataset
    custom_predictions = custom_tree.predict_batch(X_test)

    custom_accuracy = calculate_accuracy(
        y_test,
        custom_predictions
    )

    # =====================================
    # Scikit-learn decision tree
    # =====================================

    sklearn_tree = build_sklearn_tree()

    # Train the model using development data
    sklearn_tree.fit(X_train, y_train)

    # Generate predictions on the same test dataset
    sklearn_predictions = sklearn_tree.predict(X_test)

    sklearn_accuracy = calculate_accuracy(
        y_test,
        sklearn_predictions
    )

    # Retrieve the trained classifier
    classifier = sklearn_tree.named_steps["classifier"]

    # =====================================
    # Majority-class baseline
    # =====================================

    # Identify the most common development label
    majority_class = y_train.mode()[0]

    baseline_accuracy = (
        y_test == majority_class
    ).mean() * 100

    # =====================================
    # Display results
    # =====================================

    print("\n===== DATASET INFORMATION =====")

    print("Development patients:", len(X_train))
    print("Test patients:", len(X_test))

    print("\n===== CUSTOM DECISION TREE =====")

    print("Total nodes:", custom_tree.count_nodes())
    print("Leaf nodes:", custom_tree.count_leaves())
    print("Tree height:", custom_tree.height())
    print(f"Test accuracy: {custom_accuracy:.2f}%")

    print("\n===== SCIKIT-LEARN DECISION TREE =====")

    print("Total nodes:", classifier.tree_.node_count)
    print("Leaf nodes:", classifier.get_n_leaves())
    print("Tree height:", classifier.get_depth())
    print(f"Test accuracy: {sklearn_accuracy:.2f}%")

    print("\n===== MODEL COMPARISON =====")

    print(f"Baseline accuracy: {baseline_accuracy:.2f}%")
    print(f"Custom tree accuracy: {custom_accuracy:.2f}%")
    print(f"Scikit-learn accuracy: {sklearn_accuracy:.2f}%")

    print(
        f"Accuracy difference: "
        f"{sklearn_accuracy - custom_accuracy:.2f} "
        f"percentage points"
    )


if __name__ == "__main__":
    main()