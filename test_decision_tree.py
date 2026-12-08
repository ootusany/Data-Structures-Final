import unittest
import pandas as pd

from decision_tree import (
    DecisionTreeNode,
    DecisionTree,
    leaf,
    branch,
    build_high_admission_subtree,
    build_moderate_admission_subtree,
    build_zero_admission_subtree,
    build_tree,
    calculate_accuracy
)

class TestDecisionTreeNode(unittest.TestCase):

    # Check whether a prediction node is identified as a leaf
    def test_is_leaf(self):
        node = leaf("High Risk")

        self.assertTrue(node.is_leaf())

    # Check whether a decision node is not a leaf
    def test_is_not_leaf(self):
        node = branch(
            "Age",
            65,
            leaf("High Risk"),
            leaf("Low Risk")
        )

        self.assertFalse(node.is_leaf())

    # Test the greater-than-or-equal-to operator
    def test_greater_equal(self):
        node = DecisionTreeNode(
            feature="Age",
            threshold=65,
            operator=">="
        )

        self.assertTrue(node.evaluate({"Age": 70}))
        self.assertTrue(node.evaluate({"Age": 65}))
        self.assertFalse(node.evaluate({"Age": 60}))

    # Test the less-than operator
    def test_less_than(self):
        node = DecisionTreeNode(
            feature="Heart_Rate",
            threshold=60,
            operator="<"
        )

        self.assertTrue(node.evaluate({"Heart_Rate": 55}))
        self.assertFalse(node.evaluate({"Heart_Rate": 60}))

    # Test membership in a diagnosis set
    def test_membership(self):
        node = DecisionTreeNode(
            feature="icd_codes",
            threshold={"I50.9", "J44.9", "N18.9"},
            operator="in"
        )

        self.assertTrue(node.evaluate({"icd_codes": "I50.9"}))
        self.assertFalse(node.evaluate({"icd_codes": "I10"}))

    # Test an unsupported comparison operator
    def test_invalid_operator(self):
        node = DecisionTreeNode(
            feature="Age",
            threshold=65,
            operator="invalid"
        )

        with self.assertRaises(ValueError):
            node.evaluate({"Age": 70})

class TestRecursivePrediction(unittest.TestCase):

    # Construct a small tree before each test
    def setUp(self):

        chronic_node = branch(
            "chronic_conditions",
            2,
            leaf("High Risk"),
            leaf("Moderate Risk")
        )

        root = branch(
            "Age",
            65,
            chronic_node,
            leaf("Low Risk")
        )

        self.tree = DecisionTree(root)

    # Test traversal to the High Risk leaf
    def test_high_risk(self):
        patient = {
            "Age": 70,
            "chronic_conditions": 3
        }

        self.assertEqual(
            self.tree.predict(patient),
            "High Risk"
        )

    # Test traversal to the Moderate Risk leaf
    def test_moderate_risk(self):
        patient = {
            "Age": 70,
            "chronic_conditions": 1
        }

        self.assertEqual(
            self.tree.predict(patient),
            "Moderate Risk"
        )

    # Test traversal to the Low Risk leaf
    def test_low_risk(self):
        patient = {
            "Age": 40,
            "chronic_conditions": 3
        }

        self.assertEqual(
            self.tree.predict(patient),
            "Low Risk"
        )

class TestTreeStructure(unittest.TestCase):

    def setUp(self):
        self.tree = DecisionTree(build_tree())

    # Verify the high-admission subtree
    def test_high_admission_size(self):
        tree = DecisionTree(build_high_admission_subtree())

        self.assertEqual(tree.count_nodes(), 29)

    # Verify the moderate-admission subtree
    def test_moderate_admission_size(self):
        tree = DecisionTree(build_moderate_admission_subtree())

        self.assertEqual(tree.count_nodes(), 29)

    # Verify the zero-admission subtree
    def test_zero_admission_size(self):
        tree = DecisionTree(build_zero_admission_subtree())

        self.assertEqual(tree.count_nodes(), 37)

    # Verify total number of nodes
    def test_total_nodes(self):
        self.assertEqual(self.tree.count_nodes(), 97)

    # Verify number of leaf nodes
    def test_leaf_nodes(self):
        self.assertEqual(self.tree.count_leaves(), 49)

    # Verify number of decision nodes
    def test_decision_nodes(self):
        decisions = (
            self.tree.count_nodes()
            - self.tree.count_leaves()
        )

        self.assertEqual(decisions, 48)

    # Verify the height of the tree
    def test_tree_height(self):
        self.assertEqual(self.tree.height(), 9)

    # Verify the full binary tree property
    def test_binary_tree_property(self):
        leaves = self.tree.count_leaves()

        decisions = self.tree.count_nodes() - leaves

        self.assertEqual(leaves, decisions + 1)
class TestCompletePrediction(unittest.TestCase):

    def setUp(self):
        self.tree = DecisionTree(build_tree())

        # Default patient attributes
        self.patient = {
            "Age": 45,
            "Systolic_BP": 120,
            "Diastolic_BP": 80,
            "Heart_Rate": 80,
            "previous_admissions": 0,
            "chronic_conditions": 0,
            "length_of_stay": 5,
            "icd_codes": "K21.9"
        }

    # Test a patient entering the high-admission subtree
    def test_high_admission(self):
        self.patient["previous_admissions"] = 5
        self.patient["chronic_conditions"] = 2

        self.assertEqual(
            self.tree.predict(self.patient),
            "High Risk"
        )

    # Test a patient entering the moderate-admission subtree
    def test_moderate_admission(self):
        self.patient["previous_admissions"] = 2
        self.patient["chronic_conditions"] = 3
        self.patient["icd_codes"] = "I50.9"

        self.assertEqual(
            self.tree.predict(self.patient),
            "High Risk"
        )

    # Test a patient entering the zero-admission subtree
    def test_zero_admission(self):
        self.assertEqual(
            self.tree.predict(self.patient),
            "Low Risk"
        )

    # Test the boundary between high and moderate admissions
    def test_admission_boundary(self):
        self.patient["previous_admissions"] = 3
        self.patient["chronic_conditions"] = 4

        self.assertEqual(
            self.tree.predict(self.patient),
            "High Risk"
        )

    # Test the previously corrected high heart rate branch
    def test_high_heart_rate(self):
        self.patient["Heart_Rate"] = 105
        self.patient["Systolic_BP"] = 145

        self.assertEqual(
            self.tree.predict(self.patient),
            "Moderate Risk"
        )

    # Test the previously corrected low heart rate branch
    def test_low_heart_rate(self):
        self.patient["Heart_Rate"] = 55
        self.patient["Systolic_BP"] = 145

        self.assertEqual(
            self.tree.predict(self.patient),
            "Moderate Risk"
        )

    # Test the previously corrected age branch
    def test_age_branch(self):
        self.patient["Age"] = 70
        self.patient["icd_codes"] = "I50.9"

        self.assertEqual(
            self.tree.predict(self.patient),
            "Moderate Risk"
        )

class TestBatchPrediction(unittest.TestCase):

    def setUp(self):

        root = branch(
            "Age",
            65,
            leaf("High Risk"),
            leaf("Low Risk")
        )

        self.tree = DecisionTree(root)

    # Verify predictions for multiple patients
    def test_batch_prediction(self):

        patients = pd.DataFrame({
            "Age": [70, 30, 65, 50]
        })

        expected = [
            "High Risk",
            "Low Risk",
            "High Risk",
            "Low Risk"
        ]

        self.assertEqual(
            self.tree.predict_batch(patients),
            expected
        )

    # Verify that every patient receives a prediction
    def test_prediction_count(self):

        patients = pd.DataFrame({
            "Age": [20, 30, 40, 50, 60]
        })

        predictions = self.tree.predict_batch(patients)

        self.assertEqual(
            len(predictions),
            len(patients)
        )

    # Verify that an empty dataset returns an empty list
    def test_empty_batch(self):

        patients = pd.DataFrame(columns=["Age"])

        self.assertEqual(
            self.tree.predict_batch(patients),
            []
        )

class TestAccuracy(unittest.TestCase):

    # All predictions are correct
    def test_perfect_accuracy(self):

        actual = ["High Risk", "Low Risk"]
        predicted = ["High Risk", "Low Risk"]

        self.assertEqual(
            calculate_accuracy(actual, predicted),
            100.0
        )

    # Half of the predictions are correct
    def test_partial_accuracy(self):

        actual = ["High Risk", "Low Risk"]
        predicted = ["High Risk", "Moderate Risk"]

        self.assertEqual(
            calculate_accuracy(actual, predicted),
            50.0
        )

    # No predictions are correct
    def test_zero_accuracy(self):

        actual = ["High Risk", "Low Risk"]
        predicted = ["Low Risk", "High Risk"]

        self.assertEqual(
            calculate_accuracy(actual, predicted),
            0.0
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)