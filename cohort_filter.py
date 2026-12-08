import argparse
import pandas as pd

def load_data(filename="patients_data.csv"):
    patients = pd.read_csv(filename)

    return patients

def filter_patients(
    patients,
    min_age=None,
    max_age=None,
    gender=None,
    min_systolic_bp=None,
    max_systolic_bp=None,
    min_diastolic_bp=None,
    max_diastolic_bp=None,
    min_heart_rate=None,
    max_heart_rate=None,
    min_previous_admissions=None,
    max_previous_admissions=None,
    min_length_of_stay=None,
    max_length_of_stay=None,
    min_chronic_conditions=None,
    max_chronic_conditions=None,
    icd_code=None,
    risk_label=None
):
    filtered = patients
    # Filter by age
    if min_age is not None:
        filtered = filtered[filtered["Age"] >= min_age]
    if max_age is not None:
        filtered = filtered[filtered["Age"] <= max_age]
    # Filter by gender
    if gender is not None:
        filtered = filtered[filtered["Gender"] == gender]
    # Filter by systolic blood pressure
    if min_systolic_bp is not None:
        filtered = filtered[filtered["Systolic_BP"] >= min_systolic_bp]
    if max_systolic_bp is not None:
        filtered = filtered[filtered["Systolic_BP"] <= max_systolic_bp]
    # Filter by diastolic blood pressure
    if min_diastolic_bp is not None:
        filtered = filtered[filtered["Diastolic_BP"] >= min_diastolic_bp]
    if max_diastolic_bp is not None:
        filtered = filtered[filtered["Diastolic_BP"] <= max_diastolic_bp]
    # Filter by heart rate
    if min_heart_rate is not None:
        filtered = filtered[filtered["Heart_Rate"] >= min_heart_rate]
    if max_heart_rate is not None:
        filtered = filtered[filtered["Heart_Rate"] <= max_heart_rate]
    # Filter by previous admissions
    if min_previous_admissions is not None:
        filtered = filtered[filtered["previous_admissions"] >= min_previous_admissions]
    if max_previous_admissions is not None:
        filtered = filtered[filtered["previous_admissions"] <= max_previous_admissions]
    # Filter by length of stay
    if min_length_of_stay is not None:
        filtered = filtered[filtered["length_of_stay"] >= min_length_of_stay]
    if max_length_of_stay is not None:
        filtered = filtered[filtered["length_of_stay"] <= max_length_of_stay]
    # Filter by chronic conditions
    if min_chronic_conditions is not None:
        filtered = filtered[filtered["chronic_conditions"] >= min_chronic_conditions]
    if max_chronic_conditions is not None:
        filtered = filtered[filtered["chronic_conditions"] <= max_chronic_conditions]
    # Filter by ICD code
    if icd_code is not None:
        filtered = filtered[filtered["icd_codes"] == icd_code]
    # Filter by risk classification
    if risk_label is not None:
        filtered = filtered[filtered["Risk_Label"] == risk_label]

    return filtered
def create_parser():

    parser = argparse.ArgumentParser(
        description="Filter synthetic patient records by clinical attributes."
    )

    # Dataset location
    parser.add_argument(
        "--filename",
        default="patients_data.csv"
    )

    # Age
    parser.add_argument("--min-age", type=int)
    parser.add_argument("--max-age", type=int)

    # Gender
    parser.add_argument(
        "--gender",
        choices=["Male", "Female"]
    )

    # Systolic blood pressure
    parser.add_argument("--min-systolic-bp", type=float)
    parser.add_argument("--max-systolic-bp", type=float)

    # Diastolic blood pressure
    parser.add_argument("--min-diastolic-bp", type=float)
    parser.add_argument("--max-diastolic-bp", type=float)

    # Heart rate
    parser.add_argument("--min-heart-rate", type=float)
    parser.add_argument("--max-heart-rate", type=float)

    # Previous admissions
    parser.add_argument("--min-previous-admissions", type=int)
    parser.add_argument("--max-previous-admissions", type=int)

    # Length of stay
    parser.add_argument("--min-length-of-stay", type=int)
    parser.add_argument("--max-length-of-stay", type=int)

    # Chronic conditions
    parser.add_argument("--min-chronic-conditions", type=int)
    parser.add_argument("--max-chronic-conditions", type=int)

    # ICD diagnosis
    parser.add_argument("--icd-code", type=str)

    # Actual synthetic risk classification
    parser.add_argument(
        "--risk-label",
        choices=["Low Risk", "Moderate Risk", "High Risk"]
    )

    return parser
def main():

    # Read command-line arguments
    args = create_parser().parse_args()

    # Convert arguments into a dictionary
    filters = vars(args).copy()

    # Extract the filename from the arguments
    filename = filters.pop("filename")

    # Load patient records
    patients = load_data(filename)

    # Apply all selected filtering conditions
    filtered_patients = filter_patients(
        patients,
        **filters
    )

    # Display filtering results
    print("\n===== COHORT FILTERING RESULTS =====")

    print("Total patients:", len(patients))
    print("Matching patients:", len(filtered_patients))

    if filtered_patients.empty:
        print("No patients match the selected conditions.")
        return

    print("\nFirst 10 matching patients:")
    print(filtered_patients.head(10).to_string(index=False))


if __name__ == "__main__":
    main()