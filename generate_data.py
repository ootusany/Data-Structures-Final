import numpy as np
import pandas as pd

Num_Patients = 50000

#function that generates patient attributes
def generate_patients(n): 
    np.random.seed(23)
    patient_ids = np.arange(1, n + 1) #returns an array of patient ids from 1 to n
    
    age = np.random.normal(60, 18, size=n) #generates random ages with mean of 60 and std of 18
    age = np.clip(age, 15, 100).astype(int) #clip ages to be between 15 and 100
    gender = np.random.choice(['Male', 'Female'], size=n, p=[0.5, 0.5]) #randomly assign gender with equal probability
    Systolic_BP = np.random.normal(130, 20, size=n) #generates random systolic blood pressure with mean of 130 and std of 20
    Systolic_BP = np.clip(Systolic_BP, 80, 220).astype(int) #clip systolic blood pressure to be between 80 and 220
    Diastolic_BP = np.random.normal(80, 12, size=n) #generates random diastolic blood pressure with mean of 80 and std of 12
    Diastolic_BP = np.clip(Diastolic_BP, 40, 130).astype(int) #clip diastolic blood pressure to be between 40 and 130
    Heart_Rate = np.random.normal(80, 15, size=n) #generates random heart rate with mean of 80 and std of 15
    Heart_Rate = np.clip(Heart_Rate, 40, 160).astype(int) #clip heart rate to be between 40 and 160
    previous_admissions = np.random.poisson(1.5, size=n) #generates random number of previous admissions with mean of 1.5
    previous_admissions = np.clip(previous_admissions, 0, 10)#clip previous admissions to be between 0 and 10
    length_of_stay = np.random.poisson(5, size=n) + 1#generates random length of stay with mean of 5 and a minmum stay of 1 day
    length_of_stay = np.clip(length_of_stay, 1, 30) #clip length of stay to be between 1 and 30
    chronic_conditions = np.random.poisson(2, size=n) #generates random number of chronic conditions with mean of 2
    chronic_conditions = np.clip(chronic_conditions, 0, 10) #clip chronic conditions to be between 0 and 10

    #generation of ICDD codes randomly assigned to patients based on their chronic conditions
    ICD_codes_list = ['I10', 'E11.9', 'I50.9', 'J44.9', 'J18.9', 'N18.9', 'K21.9', 'J45.909']
    probabilities = [0.25, 0.20, 0.15, 0.1, 0.1, 0.1, 0.05, 0.05] #probabilities for each ICD code
    ICD_codes = np.random.choice(ICD_codes_list, size=n, p=probabilities) #randomly assign ICD codes to patients based on probabilities
    patients = pd.DataFrame({
        'Patient_ID': patient_ids,
        'Age': age,
        'Gender': gender,
        'Systolic_BP': Systolic_BP,
        'Diastolic_BP': Diastolic_BP,
        'Heart_Rate': Heart_Rate,
        'previous_admissions': previous_admissions,
        'length_of_stay': length_of_stay,
        'chronic_conditions': chronic_conditions,
        'icd_codes': ICD_codes      
    })
    return patients

def calculate_risk_score(patients):
    scores = np.zeros(len(patients))

    # Score calculation based on patient age
    scores += (patients['Age'] >= 65).astype(int) * 2
    scores += (patients['Age'] >= 80).astype(int) * 1

    # Score calculation based on blood pressure
    scores += (patients['Systolic_BP'] >= 140).astype(int) * 1
    scores += (patients['Systolic_BP'] >= 160).astype(int) * 1
    scores += (patients['Diastolic_BP'] >= 90).astype(int) * 1

    # Score calculation based on heart rate
    scores += (patients['Heart_Rate'] >= 100).astype(int) * 1
    scores += (patients['Heart_Rate'] < 60).astype(int) * 1

    # Score calculation based on previous admissions
    scores += patients['previous_admissions'] * 2

    # Score calculation based on length of stay
    scores += (patients['length_of_stay'] >= 7).astype(int) * 1
    scores += (patients['length_of_stay'] >= 14).astype(int) * 1

    # Score calculation based on chronic conditions
    scores += patients['chronic_conditions'] * 1.5

    # Score calculation based on ICD codes
    scores += patients['icd_codes'].isin(['I10', 'J45.909']).astype(int) * 1
    scores += patients['icd_codes'].isin(['E11.9', 'J18.9']).astype(int) * 2
    scores += patients['icd_codes'].isin(['J44.9', 'N18.9']).astype(int) * 3
    scores += patients['icd_codes'].isin(['I50.9']).astype(int) * 4

    # Add some random noise to the scores to simulate variability
    noise = np.random.normal(0, 2, len(patients))
    scores += noise
    scores = np.maximum(scores, 0)#prevent negative scores

    return scores

def assign_risk_labels(scores):
    conditions = [
        scores < 7,
        scores < 13
    ]

    choices = [
        "Low Risk",
        "Moderate Risk"
    ]

    return np.select(conditions, choices, default="High Risk")
def main():
    patients = generate_patients(Num_Patients)

    scores = calculate_risk_score(patients)

    patients["Risk_Label"] = assign_risk_labels(scores)
    assert patients["Patient_ID"].is_unique
    assert patients.isnull().sum().sum() == 0
    patients.to_csv("patients_data.csv", index=False)

if __name__ == "__main__":
    main()