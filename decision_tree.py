import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
class DecisionTreeNode:
    def __init__(
        self,
        feature=None,
        threshold=None,
        operator=">=",
        left=None,
        right=None,
        prediction=None
    ):
        self.feature = feature
        self.threshold = threshold
        self.operator = operator
        self.left = left
        self.right = right
        self.prediction = prediction

    def is_leaf(self):
        # A leaf holds the final risk label.
        return self.prediction is not None
        
    def evaluate(self, patient): 
        # Retrieve the patient attribute used by this decision node.
        value = patient[self.feature]

        if self.operator == ">=":
            return value >= self.threshold

        elif self.operator == ">":
            return value > self.threshold
            
        elif self.operator == "<=":
            return value <= self.threshold
            
        elif self.operator == "<":
            return value < self.threshold
            
        elif self.operator == "==":
            return value == self.threshold
            
        elif self.operator == "in":
            return value in self.threshold

        else:
            raise ValueError("Invalid operator")

class DecisionTree:
    def __init__(self, root):
        self.root = root

    # Predict one patient risk
    def predict(self, patient):
        return self._predict_recursive(self.root, patient)
    #predict multiple patients risk
    def predict_batch(self, patients):
        predictions = []
        for _, patient in patients.iterrows():
            prediction = self.predict(patient)
            predictions.append(prediction)
        return predictions  

    
    def _predict_recursive(self, node, patient):
        if node.is_leaf():
            return node.prediction

        if node.evaluate(patient):
            return self._predict_recursive(node.left, patient)
        else:
            return self._predict_recursive(node.right, patient)

    # Count total nodes
    def count_nodes(self):
        return self._count_nodes(self.root)

    def _count_nodes(self, node):
        if node is None:
            return 0

        return (
            1
            + self._count_nodes(node.left)
            + self._count_nodes(node.right)
        )

    # Count leaf nodes
    def count_leaves(self):
        return self._count_leaves(self.root)

    def _count_leaves(self, node):
        if node is None:
            return 0

        if node.is_leaf():
            return 1

        return (
            self._count_leaves(node.left)
            + self._count_leaves(node.right)
        )

    # Calculate tree height
    def height(self):
        return self._height(self.root)

    def _height(self, node):
        if node is None:
            return -1

        return 1 + max(
            self._height(node.left),
            self._height(node.right)
        )

def leaf(prediction):
    # Create a terminal node containing a risk label.
    return DecisionTreeNode(prediction=prediction)

def branch(feature, threshold, left, right, operator=">="):
    # True goes left; False goes right.
    return DecisionTreeNode(
        feature=feature, 
        threshold=threshold, 
        operator=operator, 
        left=left, 
        right=right
    )
HIGH_WEIGHT_DIAGNOSES = {
    "I50.9",
    "J44.9",
    "N18.9"
}

MODERATE_OR_HIGH_WEIGHT_DIAGNOSES = {
    "E11.9",
    "J18.9",
    "I50.9",
    "J44.9",
    "N18.9"
}
def build_high_admission_subtree():
    # Handles patients with 3 or more previous admissions.
    # If diagnosis code is in the higher-weight group: High Risk; otherwise: Moderate Risk.
    diagnosis_node = branch(
        feature="icd_codes",
        threshold=HIGH_WEIGHT_DIAGNOSES,
        operator="in",
        left=leaf("High Risk"),
        right=leaf("Moderate Risk")
    )

    # If chronic conditions >= 1: High Risk; otherwise: diagnosis node.
    five_or_more = branch(
        feature = "chronic_conditions",
        threshold = 1,
        left = leaf("High Risk"),
        right = diagnosis_node
    )

    # If systolic BP >= 160: High Risk; otherwise: Moderate Risk.
    bp_node = branch(
        feature="Systolic_BP",
        threshold=160,
        operator=">=",
        left=leaf("High Risk"),
        right=leaf("Moderate Risk")
    )

    # If age >= 65: High Risk; otherwise: bp node.
    age_node = branch(
        feature="Age",
        threshold=65,
        operator=">=",
        left=leaf("High Risk"),
        right=bp_node
    )
    
    # If diagnosis code is in the higher-weight group: High Risk; otherwise: age node.
    diagnosis_branch= branch(
        feature="icd_codes",
        threshold=HIGH_WEIGHT_DIAGNOSES,
        operator="in",
        left=leaf("High Risk"),
        right=age_node
    )
    # Patients with fewer than 2 chronic conditions

    # If diagnosis code is in the moderate-or-higher-weight group: Moderate Risk; otherwise: Low Risk.
    diagnosis_weight_node = branch(
        "icd_codes",
        MODERATE_OR_HIGH_WEIGHT_DIAGNOSES,
        leaf("Moderate Risk"),
        leaf("Low Risk"),
        operator="in"
    )

    # If chronic conditions >= 1: Moderate Risk; otherwise: diagnosis weight node.
    chronic_one_node = branch(
        "chronic_conditions",
        1,
        leaf("Moderate Risk"),
        diagnosis_weight_node
    )

    # If previous admissions >= 4: Moderate Risk; otherwise: chronic one node.
    admissions_four_node = branch(
        "previous_admissions",
        4,
        leaf("Moderate Risk"),
        chronic_one_node
    )
    # If length of stay >= 7: Moderate Risk; otherwise: admissions four node.
    stay_node = branch(
        "length_of_stay",
        7,
        leaf("Moderate Risk"),
        admissions_four_node
    )

    # If diagnosis code is in the higher-weight group: High Risk; otherwise: Moderate Risk.
    older_diagnosis_node = branch(
        "icd_codes",
        HIGH_WEIGHT_DIAGNOSES,
        leaf("High Risk"),
        leaf("Moderate Risk"),
        operator="in"
    )

    # If age >= 65: older diagnosis node; otherwise: stay node.
    low_chronic_node = branch(
        "Age",
        65,
        older_diagnosis_node,
        stay_node
    )
    
    # If chronic conditions >= 2: diagnosis branch; otherwise: low chronic node.
    chronic_two_node = branch(
        "chronic_conditions",
        2,
        diagnosis_branch,
        low_chronic_node
    )

    # If chronic conditions >= 4: High Risk; otherwise: chronic two node.
    three_or_four = branch(
        "chronic_conditions",
        4,
        leaf("High Risk"),
        chronic_two_node
    )

    # If previous admissions >= 5: five or more; otherwise: three or four.
    root = branch(
        "previous_admissions",
        5,
        five_or_more,
        three_or_four
    )

    return root

def build_moderate_admission_subtree():
    # Handles patients with 1 or 2 previous admissions.

    # Patients with zero chronic conditions
    # If diagnosis code is in the higher-weight group: Moderate Risk; otherwise: Low Risk.
    zero_chronic = branch(
        "icd_codes",
        HIGH_WEIGHT_DIAGNOSES,
        leaf("Moderate Risk"),
        leaf("Low Risk"),
        operator="in"
    )

    # Patients with one chronic condition
    # If heart rate < 60: Moderate Risk; otherwise: Low Risk.
    low_hr_node = branch(
        "Heart_Rate",
        60,
        leaf("Moderate Risk"),
        leaf("Low Risk"),
        operator="<"
    )

    # If heart rate >= 100: Moderate Risk; otherwise: low hr node.
    high_hr_node = branch(
        "Heart_Rate",
        100,
        leaf("Moderate Risk"),
        low_hr_node
    )

    # If diastolic BP >= 90: Moderate Risk; otherwise: high hr node.
    diastolic_node = branch(
        "Diastolic_BP",
        90,
        leaf("Moderate Risk"),
        high_hr_node
    )

    # If age >= 65: Moderate Risk; otherwise: diastolic node.
    one_chronic = branch(
        "Age",
        65,
        leaf("Moderate Risk"),
        diastolic_node
    )

    # Patients with fewer than two chronic conditions
    # If chronic conditions >= 1: one chronic; otherwise: zero chronic.
    low_chronic = branch(
        "chronic_conditions",
        1,
        one_chronic,
        zero_chronic
    )

    # Patients with two or three chronic conditions
    # If length of stay >= 7: High Risk; otherwise: Moderate Risk.
    stay_node = branch(
        "length_of_stay",
        7,
        leaf("High Risk"),
        leaf("Moderate Risk")
    )

    # If systolic BP >= 160: stay node; otherwise: Moderate Risk.
    systolic_node = branch(
        "Systolic_BP",
        160,
        stay_node,
        leaf("Moderate Risk")
    )

    # If previous admissions >= 2: High Risk; otherwise: Moderate Risk.
    admissions_node = branch(
        "previous_admissions",
        2,
        leaf("High Risk"),
        leaf("Moderate Risk")
    )

    # If diagnosis code is in the higher-weight group: admissions node; otherwise: systolic node.
    moderate_chronic = branch(
        "icd_codes",
        HIGH_WEIGHT_DIAGNOSES,
        admissions_node,
        systolic_node,
        operator="in"
    )

    # Patients with fewer than four chronic conditions
    # If chronic conditions >= 2: moderate chronic; otherwise: low chronic.
    chronic_two_node = branch(
        "chronic_conditions",
        2,
        moderate_chronic,
        low_chronic
    )

    # Patients with four or more chronic conditions
    # If age >= 65: High Risk; otherwise: Moderate Risk.
    age_node = branch(
        "Age",
        65,
        leaf("High Risk"),
        leaf("Moderate Risk")
    )

    # If diagnosis code is in the higher-weight group: High Risk; otherwise: age node.
    high_chronic = branch(
        "icd_codes",
        HIGH_WEIGHT_DIAGNOSES,
        leaf("High Risk"),
        age_node,
        operator="in"
    )

    # Root of the moderate-admission subtree
    # If chronic conditions >= 4: high chronic; otherwise: chronic two node.
    root = branch(
        "chronic_conditions",
        4,
        high_chronic,
        chronic_two_node
    )

    return root

def build_zero_admission_subtree():
    # Handles patients with no previous admissions.
    # Patients with 0-1 chronic conditions 
    # If systolic BP >= 140: Moderate Risk; otherwise: Low Risk.
    high_hr_bp_node = branch(
        "Systolic_BP",
        140,
        leaf("Moderate Risk"),
        leaf("Low Risk")
    )
    # If systolic BP >= 140: Moderate Risk; otherwise: Low Risk.
    low_hr_bp_node = branch(
        "Systolic_BP",
        140,
        leaf("Moderate Risk"),
        leaf("Low Risk")
    )
    # If heart rate < 60: low hr bp node; otherwise: Low Risk.
    low_hr_node = branch(
        "Heart_Rate",
        60,
        low_hr_bp_node,
        leaf("Low Risk"),
        operator="<"
    )
    # If heart rate >= 100: high hr bp node; otherwise: low hr node.
    high_hr_node = branch(
        "Heart_Rate",
        100,
        high_hr_bp_node,
        low_hr_node
    )
    # If age >= 65: Moderate Risk; otherwise: Low Risk.
    low_age_node = branch(
        "Age",
        65,
        leaf("Moderate Risk"),
        leaf("Low Risk")
    )
    # If length of stay >= 14: Moderate Risk; otherwise: low age node.
    long_stay_node = branch(
        "length_of_stay",
        14,
        leaf("Moderate Risk"),
        low_age_node
    )
    # If diagnosis code is in the higher-weight group: long stay node; otherwise: high hr node.
    low_chronic_node = branch(
        "icd_codes",
        HIGH_WEIGHT_DIAGNOSES,
        long_stay_node,
        high_hr_node,
        operator="in"
    )

    # Patients with 2-3 chronic conditions
    #Patient younger than 65 
    # If length of stay >= 7: Moderate Risk; otherwise: Low Risk.
    stay_node = branch(
        "length_of_stay",
        7,
        leaf("Moderate Risk"),
        leaf("Low Risk")
    )
    # If diagnosis code is in the higher-weight group: Moderate Risk; otherwise: stay node.
    younger_diagnosis_node = branch(
        "icd_codes",
        HIGH_WEIGHT_DIAGNOSES,
        leaf("Moderate Risk"),
        stay_node,
        operator="in"
    )
    #patient aged 65 or older
    # If diastolic BP >= 90: High Risk; otherwise: Moderate Risk.
    diastolic_node = branch(
        "Diastolic_BP",
        90,
        leaf("High Risk"),
        leaf("Moderate Risk")
    )


    # If systolic BP >= 140: diastolic node; otherwise: Moderate Risk.
    systolic_node = branch(
        "Systolic_BP",
        140,
        diastolic_node,
        leaf("Moderate Risk")
    )

    # If diagnosis code is in the higher-weight group: systolic node; otherwise: Moderate Risk.
    older_diagnosis_node = branch(
        "icd_codes",
        HIGH_WEIGHT_DIAGNOSES,
        systolic_node,
        leaf("Moderate Risk"),
        operator="in"
    )

    # If age >= 65: older diagnosis node; otherwise: younger diagnosis node.
    moderate_chronic_node = branch(
        "Age",
        65,
        older_diagnosis_node,
        younger_diagnosis_node
    )

    #connect patients with fewer than 4 chronic condition
    # If chronic conditions >= 2: moderate chronic node; otherwise: low chronic node.
    chronic_two_node = branch(
        "chronic_conditions",
        2,
        moderate_chronic_node,
        low_chronic_node
    )

    #patients with 4-5 chronic conditions
    # If age >= 80: High Risk; otherwise: Moderate Risk.
    age_eighty_node = branch(
        "Age",
        80,
        leaf("High Risk"),
        leaf("Moderate Risk")
    )
    # If diagnosis code is in the higher-weight group: High Risk; otherwise: age eighty node.
    high_chronic_node = branch(
        "icd_codes",
        HIGH_WEIGHT_DIAGNOSES,
        leaf("High Risk"),
        age_eighty_node,
        operator="in"
    )
    # If chronic conditions >= 4: high chronic node; otherwise: chronic two node.
    chronic_four_node = branch(
        "chronic_conditions",
        4,
        high_chronic_node,
        chronic_two_node
    )

    #patients with 6 or more chronic conditions
    # If chronic conditions >= 6: High Risk; otherwise: chronic four node.
    root = branch(
        "chronic_conditions",
        6,
        leaf("High Risk"),
        chronic_four_node
    )

    return root


def build_tree():

    high_admission = build_high_admission_subtree()

    moderate_admission = build_moderate_admission_subtree()

    zero_admission = build_zero_admission_subtree()

    # If previous admissions >= 1: moderate admission; otherwise: zero admission.
    lower_admission = branch(
        feature="previous_admissions",
        threshold=1,
        left=moderate_admission,
        right=zero_admission
    )

    # If previous admissions >= 3: high admission; otherwise: lower admission.
    root = branch(
        feature="previous_admissions",
        threshold=3,
        left=high_admission,
        right=lower_admission
    )

    return root

def calculate_accuracy(actual, predicted):
    correct = 0

    # Compare each actual label with its predicted label
    for actual_label, predicted_label in zip(actual, predicted):
        if actual_label == predicted_label:
            correct += 1

    return (correct / len(actual)) * 100
def evaluate_predictions(actual, predicted):

    labels = ["Low Risk", "Moderate Risk", "High Risk"]

    # Create confusion matrix
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=labels
    )

    # Display confusion matrix as a table
    print("\n===== CONFUSION MATRIX =====")

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    print(matrix_df)

    # Display performance for each risk category
    print("\n===== CLASSIFICATION REPORT =====")

    print(classification_report(
        actual,
        predicted,
        labels=labels,
        zero_division=0
    ))

    # Visualize the confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    display.plot(cmap="Blues")

    plt.title("Custom Decision Tree - Confusion Matrix")
    plt.tight_layout()
    plt.show()
def main():

    # Construct the complete decision tree
    tree = DecisionTree(build_tree())

    # Display tree statistics
    print("Total nodes:", tree.count_nodes())
    print("Leaf nodes:", tree.count_leaves())
    print("Decision nodes:", tree.count_nodes() - tree.count_leaves())
    print("Tree height:", tree.height())

    # Load patient data
    patients = pd.read_csv("patients_data.csv")

    # Split data into development and testing sets
    development_data, test_data = train_test_split(
        patients,
        test_size=0.2,
        random_state=42,
        stratify=patients["Risk_Label"]
    )

    print("Development patients:", len(development_data))
    print("Test patients:", len(test_data))

    # Separate the actual labels from the patient features
    actual = development_data["Risk_Label"].tolist()

    features = development_data.drop(
        columns=["Patient_ID", "Gender", "Risk_Label"]
    )

    # Generate predictions
    predicted = tree.predict_batch(features)

    # Calculate accuracy
    accuracy = calculate_accuracy(actual, predicted)

    # Display model performance
    print("\n===== CUSTOM DECISION TREE RESULTS =====")
    print("Total predictions:", len(predicted))
    print(f"Accuracy: {accuracy:.2f}%")

    # Compare actual and predicted risk labels
    results = pd.DataFrame({
        "Actual": actual,
        "Predicted": predicted
    })

    results["Correct"] = (
        results["Actual"] == results["Predicted"]
    )

    print("\nFirst 10 predictions:")
    print(results.head(10))
    evaluate_predictions(actual, predicted)
    # Identify the most common risk classification
    majority_class = development_data["Risk_Label"].mode()[0]

    # Calculate accuracy if every prediction was the majority class
    baseline_accuracy = (
        development_data["Risk_Label"] == majority_class
    ).mean() * 100

    print("\n===== BASELINE COMPARISON =====")

    print("Majority class:", majority_class)

    print(f"Baseline accuracy: {baseline_accuracy:.2f}%")

    print(f"Custom tree accuracy: {accuracy:.2f}%")

    print(f"Improvement: {accuracy - baseline_accuracy:.2f} percentage points")

if __name__ == "__main__":
    main()
