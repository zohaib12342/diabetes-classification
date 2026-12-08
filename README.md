 Diabetes Classification Using Scikit-learn, Git and DVC

 1. Project Overview

This project focuses on predicting diabetes using machine learning classification algorithms. It uses Python and Scikit-learn for data preprocessing, model training, and evaluation. Git and GitHub are used for source code version control, while DVC is used to track datasets and trained models.

 2. Objectives

- Preprocess the diabetes dataset.
- Split the dataset into training and testing sets using stratified sampling.
- Apply Min-Max scaling to numerical features.
- Handle class imbalance using SMOTE on training data only.
- Train three machine learning classification models.
- Evaluate models using Accuracy, Precision, and Recall.
- Track datasets and trained models using DVC.
- Maintain and publish the project using Git and GitHub.

 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Joblib
- Git and GitHub
- DVC (Data Version Control)

 4. Dataset

The project uses a synthetic diabetes dataset containing:

- 5,000 records
- 15 input features
- 1 target column (`diabetes`)

The target column indicates the diabetes class.

 5. Data Preprocessing

The following preprocessing steps were performed:

1. Loaded and inspected the original dataset.
2. Checked for missing values and duplicate records.
3. Split the data into 80% training and 20% testing sets using stratified sampling.
4. Applied Min-Max scaling to the feature columns.
5. Applied SMOTE only to the training data to balance the classes.
6. Kept the original test data separate for model evaluation.

 6. Machine Learning Models

Three classification algorithms were trained:

- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier

The models were trained using the balanced training dataset and evaluated using the untouched test dataset.

 7. Model Evaluation Results

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression | 96% | 98.56% | 95.20% |
| Random Forest | 100% | 100% | 100% |
| Decision Tree | 100% | 100% | 100% |

The models were compared using Accuracy, Precision, and Recall. The unusually high scores of the Random Forest and Decision Tree models should be interpreted after checking for possible data leakage and dataset characteristics.

 8. Project Structure

```text
diabetes-classification/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── results/
│
├── src/
│   ├── preprocessing.py
│   └── train_models.py
│
├── .dvc/
├── .gitignore
├── dvc.yaml
├── dvc.lock
└── README.md
```

DVC tracking files are stored in GitHub, while the actual datasets and model files are stored in the configured DVC remote.

 9. How to Run the Project

 Step 1: Clone the repository

```bash
git clone https://github.com/zohaib12342/diabetes-classification.git
cd diabetes-classification
```

 Step 2: Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```
 Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

 Step 4: Retrieve DVC-tracked files

```bash
dvc pull
```

Access to the configured DVC remote is required.

 Step 5: Run preprocessing and model training

```bash
python src/preprocessing.py
python src/train_models.py
```

 10. Version Control and Data Management

- Git is used to track source code and project documentation.
- GitHub hosts the project repository.
- DVC tracks datasets, processed data, trained models, and results.
- Google Drive is configured as the DVC remote storage.

 11. Author

Zohaib Raza

GitHub: https://github.com/zohaib12342


 Screenshots and Project Evidence

 1. Data Preprocessing
![Data Preprocessing](screenshots/data_preprocessing.png)

 Model Training
![Model Training](screenshots/model_training.png)

 3. Model Evaluation and Comparison
![Model Comparison](screenshots/model_comparison.png)

 4. DVC Tracking
![DVC Tracking](screenshots/dvc_tracking.png)

 5. Successful DVC Push
![DVC Push](screenshots/dvc_push.png)

 6. DVC Verification
![DVC Verification](screenshots/dvc_verification.png)

 7. GitHub Repository
![GitHub Repository](screenshots/github_repository.png)
