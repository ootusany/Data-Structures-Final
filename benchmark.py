import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from decision_tree import DecisionTree, build_tree

from sklearn_tree import (
    build_sklearn_tree,
    prepare_features
)

def measure_runtime(predict_function, features, repetitions=3):

    runtimes = []

    # Repeat the experiment to reduce timing variability
    for _ in range(repetitions):

        # Record the starting time
        start = time.perf_counter()

        # Generate predictions
        predict_function(features)

        # Record the ending time
        end = time.perf_counter()

        # Calculate elapsed time
        runtimes.append(end - start)

    # Return the average runtime
    return sum(runtimes) / len(runtimes)

start = time.perf_counter()

# Execute an algorithm

end = time.perf_counter()

runtime = end - start    

def benchmark_models(custom_tree, sklearn_tree, features):

    dataset_sizes = [
        1000,
        5000,
        10000,
        20000,
        30000,
        40000,
        50000
    ]

    results = []

    for size in dataset_sizes:

        # Select the same patient records for both models
        sample = features.iloc[:size]

        # Measure custom decision tree runtime
        custom_time = measure_runtime(
            custom_tree.predict_batch,
            sample
        )

        # Measure scikit-learn runtime
        sklearn_time = measure_runtime(
            sklearn_tree.predict,
            sample
        )

        # Calculate how many times faster sklearn is
        speedup = custom_time / sklearn_time

        # Store the benchmarking results
        results.append({
            "Dataset_Size": size,
            "Custom_Runtime": custom_time,
            "Sklearn_Runtime": sklearn_time,
            "Speedup": speedup
        })

        print(f"\nDataset size: {size:,}")
        print(f"Custom tree: {custom_time:.6f} seconds")
        print(f"Sklearn tree: {sklearn_time:.6f} seconds")
        print(f"Speedup: {speedup:.2f}x")

    return pd.DataFrame(results)

def plot_results(results):

    plt.figure(figsize=(10, 6))

    # Plot custom tree performance
    plt.plot(
        results["Dataset_Size"],
        results["Custom_Runtime"],
        marker="o",
        label="Custom Decision Tree"
    )

    # Plot scikit-learn performance
    plt.plot(
        results["Dataset_Size"],
        results["Sklearn_Runtime"],
        marker="s",
        label="Scikit-learn Decision Tree"
    )

    plt.xlabel("Number of Patients (N)")
    plt.ylabel("Prediction Runtime (Seconds)")

    plt.title("Decision Tree Runtime Comparison")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save the graph for project documentation
    plt.savefig(
        "runtime_comparison.png",
        dpi=300
    )

    plt.show()

def main():

    # Load all patient records
    patients = pd.read_csv("patients_data.csv")

    # Use the same development and test split
    development_data, test_data = train_test_split(
        patients,
        test_size=0.2,
        random_state=42,
        stratify=patients["Risk_Label"]
    )

    # Prepare development features for sklearn training
    X_train, y_train = prepare_features(development_data)

    # Prepare all 50,000 records for runtime benchmarking
    features, _ = prepare_features(patients)

    # Shuffle records for benchmarking
    features = features.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    # Construct the custom decision tree
    custom_tree = DecisionTree(build_tree())

    # Construct and train the sklearn decision tree
    sklearn_tree = build_sklearn_tree()
    sklearn_tree.fit(X_train, y_train)

    # Warm up both prediction functions
    custom_tree.predict_batch(features.head(100))
    sklearn_tree.predict(features.head(100))

    print("===== PERFORMANCE BENCHMARK =====")

    # Benchmark both models
    results = benchmark_models(
        custom_tree,
        sklearn_tree,
        features
    )

    # Display the complete results
    print("\n===== BENCHMARK SUMMARY =====")
    print(results.to_string(index=False))

    # Save results for documentation
    results.to_csv(
        "benchmark_results.csv",
        index=False
    )

    # Generate runtime comparison graph
    plot_results(results)


if __name__ == "__main__":
    main()