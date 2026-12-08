from cohort_filter import (
    load_data,
    filter_patients,
    create_parser
)

from decision_tree import (
    DecisionTree,
    build_tree,
    calculate_accuracy
)


def parse_arguments():

    # Reuse all existing filtering arguments
    parser = create_parser()

    parser.description = (
        "EHR Cohort Filtering and Clinical Risk Classifier"
    )

    # Enable risk prediction
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Predict risk using the custom decision tree"
    )

    # Select a specific patient
    parser.add_argument(
        "--patient-id",
        type=str,
        help="Select an individual patient by ID"
    )

    # Enter a new patient's information
    parser.add_argument(
        "--new-patient",
        action="store_true",
        help="Manually enter patient information and predict risk"
    )

    # Export results to a CSV file
    parser.add_argument(
        "--output",
        type=str,
        help="Save results to a CSV file"
    )

    args = parser.parse_args()

    if args.new_patient:
        if args.patient_id is not None or args.output is not None:
            parser.error(
                "--new-patient cannot be combined with "
                "--patient-id or --output"
            )

        other_filters = vars(args).copy()

        for key in [
            "filename", "predict", "patient_id",
            "new_patient", "output"
        ]:
            other_filters.pop(key)

        if any(value is not None for value in other_filters.values()):
            parser.error(
                "--new-patient cannot be combined with cohort filters"
            )

    return args


def predict_new_patient():

    print("\n===== ENTER PATIENT INFORMATION =====")

    try:
        patient = {
            "Age": int(input("Age: ")),
            "Systolic_BP": int(input("Systolic Blood Pressure: ")),
            "Diastolic_BP": int(input("Diastolic Blood Pressure: ")),
            "Heart_Rate": int(input("Heart Rate: ")),
            "previous_admissions": int(input("Previous Admissions: ")),
            "length_of_stay": int(input("Length of Stay: ")),
            "chronic_conditions": int(input("Chronic Conditions: ")),
            "icd_codes": input("ICD Code: ").strip().upper()
        }

    except ValueError:
        print("Invalid input. Please enter valid numbers.")
        return

    # Check for negative numerical values
    for feature, value in patient.items():

        if isinstance(value, int) and value < 0:
            print(f"Invalid value for {feature}.")
            return

    # Check for supported ICD codes
    valid_codes = {
        "I10", "J45.909", "E11.9", "J18.9",
        "J44.9", "N18.9", "I50.9", "K21.9"
    }

    if patient["icd_codes"] not in valid_codes:
        print("Invalid or unsupported ICD code.")
        print("Supported codes:", ", ".join(sorted(valid_codes)))
        return

    # Construct the custom decision tree
    tree = DecisionTree(build_tree())

    # Predict the risk of the individual patient
    prediction = tree.predict(patient)
    print("\n")
    print("FINAL PATIENT DECISION")
    print("Predicted Risk:", prediction)
   


def classify_patients(patients):

    # Construct our custom decision tree
    tree = DecisionTree(build_tree())

    # Copy records to preserve the original data
    results = patients.copy()

    # Keep only the predictive patient attributes
    features = results.drop(
        columns=["Patient_ID", "Gender", "Risk_Label"]
    )

    # Generate predictions using recursive traversal
    results["Predicted_Risk"] = tree.predict_batch(features)

    # Compare actual and predicted classifications
    results["Correct"] = (
        results["Risk_Label"] == results["Predicted_Risk"]
    )

    return results


def predict_cohort_risk(predictions):

    # Handle empty cohorts
    if len(predictions) == 0:
        return None

    # Count the number of patients in each risk category
    risk_counts = {
        "Low Risk": 0,
        "Moderate Risk": 0,
        "High Risk": 0
    }

    for prediction in predictions:
        risk_counts[prediction] += 1

    # Assign priorities in case of a tie
    risk_priority = {
        "Low Risk": 1,
        "Moderate Risk": 2,
        "High Risk": 3
    }

    # Select the most frequently predicted risk
    # If there is a tie, select the higher risk
    overall_risk = max(
        risk_counts,
        key=lambda risk: (
            risk_counts[risk],
            risk_priority[risk]
        )
    )

    return overall_risk


def display_results(results):

    print("\n===== COHORT RESULTS =====")

    print("Matching patients:", len(results))

    # Display the distribution of actual risk labels
    print("\nActual risk distribution:")
    print(results["Risk_Label"].value_counts())

    # Display prediction results if predictions exist
    if "Predicted_Risk" in results.columns:

        print("\n===== PREDICTION RESULTS =====")

        print("\nPredicted risk distribution:")

        # Count predictions in each category
        risk_counts = results["Predicted_Risk"].value_counts()

        for risk in ["Low Risk", "Moderate Risk", "High Risk"]:

            count = risk_counts.get(risk, 0)
            percentage = count / len(results) * 100

            print(f"{risk}: {count} ({percentage:.2f}%)")

        # Calculate classification accuracy
        accuracy = calculate_accuracy(
            results["Risk_Label"],
            results["Predicted_Risk"]
        )

        print("\nCorrect predictions:", results["Correct"].sum())

        print(f"Classification accuracy: {accuracy:.2f}%")

    # Display the first 10 matching records
    print("\nFirst 10 patient records:")
    print(results.head(10).to_string(index=False))

    # Display the final risk decision
    if "Predicted_Risk" in results.columns:


        if len(results) == 1:

            prediction = results["Predicted_Risk"].iloc[0]
            print("\n")
            print("FINAL PATIENT DECISION")
            print("Predicted Risk:", prediction)

        else:

            overall_risk = predict_cohort_risk(
                results["Predicted_Risk"]
            )

            print("FINAL COHORT DECISION")
            print("Overall Cohort Risk:", overall_risk)



def main():

    # Read command-line arguments
    args = parse_arguments()

    filters = vars(args).copy()

    # Separate application arguments from filtering arguments
    filename = filters.pop("filename")
    predict = filters.pop("predict")
    patient_id = filters.pop("patient_id")
    output = filters.pop("output")
    new_patient = filters.pop("new_patient")

    print(" EHR COHORT FILTERING & RISK CLASSIFIER")


    # Individual prediction using manually entered attributes
    if new_patient:
        predict_new_patient()
        return

    # Load patient data
    patients = load_data(filename)

    print("Total patient records:", len(patients))

    # Select an individual patient if an ID is provided
    if patient_id is not None:

        patients = patients[
            patients["Patient_ID"].astype(str) == patient_id
        ]

    # Apply selected filtering conditions
    results = filter_patients(patients, **filters)

    # Handle empty results
    if results.empty:
        print("No patients match the selected conditions.")
        return

    # Generate risk predictions if requested
    if predict:
        results = classify_patients(results)

    # Display results
    display_results(results)

    # Export results if an output filename is provided
    if output is not None:

        results.to_csv(output, index=False)

        print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()