Final Project

## Project Overview

For my final project, I wanted to apply what I learned about binary trees and recursion in HW08 to a healthcare-related problem. I created a program that allows users to filter electronic health records (EHR) based on different patient attributes and classify patients into three hospital readmission risk categories: Low, Moderate, and High Risk.

I built my own decision tree from scratch and compared its accuracy and runtime with scikit-learn's decision tree.

The dataset contains 50,000 synthetic patient records.

## Key Points
- Built a binary decision tree with 97 nodes, 48 decision nodes, and 49 leaf nodes, with a height of 9.
- Used left and right child references to connect decision nodes and subtrees.
- Used recursive traversal to make predictions, count nodes and leaves, and calculate tree height.
- Used pandas and NumPy to generate and manage synthetic patient records.
- Used Boolean filtering to filter patients based on multiple conditions.
- Used numerical comparisons and set membership to evaluate patient attributes.
- Implemented batch prediction by calling the recursive prediction method for each patient.
- Used argparse to implement command-line filtering, prediction, and CSV export.
- Wrote 30 unit tests using unittest.
- Used scikit-learn to compare model performance.
- Used matplotlib to visualize benchmarking results.

# generate_data:
I generated 50,000 synthetic patient records containing the following attributes:

- Patient ID
- Age
- Gender
- Systolic blood pressure
- Diastolic blood pressure
- Heart rate
- Previous hospital admissions
- Length of stay
- Number of chronic conditions
- ICD diagnosis codes
- Risk classification

I used a weighted scoring system to generate the risk classifications. Attributes such as previous admissions and chronic conditions contributed more to the risk score than other attributes.
I also added random noise with a standard deviation of 2 so that the labels would not be completely predictable.

# cohort_filter
The filtering function allows users to select patients based on multiple attributes. All filtering conditions are optional, so users only need to provide the conditions they are interested in.
For example, a user can select patients who are at least 65 years old and have a systolic blood pressure of at least 140.

# decision_tree
I created two main classes:
**DecisionTreeNode**

- Stores the feature, threshold, and comparison operator.
- Stores references to the left and right children.
- Evaluates conditions using patient attributes.
- Stores a risk classification if the node is a leaf.

**DecisionTree**

- Predicts individual patient risk.
- Makes predictions for multiple patients by recursively follows the left or right child based on the result of each condition until a leaf node is reached.
- Counts nodes and leaves.
- Calculates tree height.

I divided the tree into three subtrees based on the number of previous hospital admissions. I chose previous admissions as the starting point because it was one of the  most heavily weighted attributes in the risk scoring system used to generate the dataset.

The three subtrees are:

- **High-admission subtree (3 or more admissions):** Evaluates
  whether additional factors, such as chronic conditions, age,
  blood pressure, and diagnosis codes, further increase the
  patient's risk.

- **Moderate-admission subtree (1–2 admissions):** Evaluates a
  combination of patient attributes to determine whether the
  patient should be classified as Low, Moderate, or High Risk.

- **Zero-admission subtree (0 admissions):** Relies more heavily
  on other risk factors, such as chronic conditions, age,
  diagnosis codes, blood pressure, and heart rate.

Dividing the tree into three subtrees made it easier to construct,
organize, debug, and test the decision rules. It also allowed me to
apply different decision rules depending on the patient's admission
history.

Each subtree was constructed separately and then connected to
the main tree using child node references.

The decision rules were manually selected based on the weighted scoring system used to generate the synthetic risk labels.

The main algorithm used for prediction is recursive traversal(top down).This is similar to preorder traversal because the parent node is evaluated before its children. However, instead of visiting both subtrees, the algorithm follows only one path from the root to a leaf node, resulting in a worst-case time complexity of O(h), where h is the height of the tree.

## Project Files
## Project Files

| File | Purpose |
| --- | --- |
| `main.py` | Runs the main application, including filtering and risk prediction. |
| `generate_data.py` | Generates 50,000 synthetic patient records. |
| `patients_data.csv` | Stores the synthetic patient dataset. |
| `cohort_filter.py` | Loads and filters patient records based on selected attributes. |
| `decision_tree.py` | Implements the custom binary decision tree and recursive prediction methods. |
| `test_decision_tree.py` | Contains the 30 unit tests for the custom decision tree. |
| `sklearn_tree.py` | Compares the custom decision tree with scikit-learn. |
| `benchmark.py` | Measures and plots prediction runtimes. |
| `benchmark_results.csv` | Stores the performance benchmarking results. |
| `runtime_comparison.png` | Visualizes the runtime comparison between both decision trees. |
| `requirements.txt` | Lists the required Python libraries. |

## How to Run the Project

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Generate the dataset if it is missing:

```bash
python generate_data.py
```

View all available command-line arguments:

```bash
python main.py --help
```

### Example Commands

**Predict the risk of a new patient by manually entering their information:**

```bash
python main.py --new-patient
```

The program prompts the user to enter the patient's age, blood pressure,
heart rate, previous admissions, length of stay, chronic conditions,
and ICD diagnosis code.

The custom decision tree evaluates these attributes and returns one
final risk classification: Low Risk, Moderate Risk, or High Risk.

The patient does not need to exist in the original dataset.

Filter patients between ages 65 and 80:

```bash
python main.py --min-age 65 --max-age 80
```

Filter patients by age and blood pressure and predict their risk:

```bash
python main.py --min-age 65 --min-systolic-bp 140 --predict
```

Predict an individual patient's risk using an existing patient ID:

```bash
python main.py --patient-id 1 --predict
```

Predict the risk of all patients:

```bash
python main.py --predict
```

Export filtered patients and their predictions:

```bash
python main.py --min-age 65 --predict --output classified_patients.csv
```

## Testing

Run the unit tests using:

```bash
python -m unittest discover -v
```

All 30 unit tests passed.

The tests cover:

- Comparison operators and boundary conditions.
- Leaf node identification.
- Recursive prediction.
- Individual subtree sizes.
- Total nodes, leaves, and tree height.
- Batch prediction.
- Accuracy calculations.

I also tested the command-line application with multiple filtering conditions, individual patients, empty cohorts, invalid arguments, and CSV export.


## Big-O Analysis

Variables:

- N = Number of patients
- M = Number of nodes in the tree
- h = Height of the tree
- k = Number of filtering conditions

| Operation | Time Complexity | Space Complexity |
| --- | --- | --- |
| Evaluate a node | O(1) | O(1) |
| Predict one patient | O(h) | O(h) |
| Batch prediction | O(Nh) | O(N + h) |
| Count nodes | O(M) | O(h) |
| Count leaves | O(M) | O(h) |
| Calculate tree height | O(M) | O(h) |
| Construct the tree | O(M) | O(M) |
| Cohort filtering | O(Nk) | O(N) |



## Lessons Learned
### Data Structures and Recursion

This project helped me understand how binary trees can be used for more than searching for values.

I was able to apply concepts from my BST assignment to a classification problem. I also gained a better understanding of the difference between traversing a single path and traversing an entire tree.

### Debugging and Testing

One of the main challenges I encountered was connecting the different subtrees. When I first completed my tree, I expected 97 nodes but only counted 83.

I discovered that I had created a branch in the zero-admission subtree but had forgotten to connect it to its parent. I also encountered errors where I accidentally switched the left and right children of some decision nodes.

These errors helped me understand the importance of checking node relationships, testing individual subtrees, and testing boundary conditions.


## Use of AI

I used ChatGPT as a project coach throughout this project. It was really helpful in dividing the project into smaller tasks so it was easy to acomplish It also helped me determine appropriate thresholds for classifying different risk levels based on patient attributes. The biggest way it helped me was by creating visual representation. These visuals helped me understand how the individual nodes and subtrees were structure and how they connected to one another. This made it easier for me to translate the tree structure into code.
