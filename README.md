🛡️ FraudShield AI

Credit Card Fraud Detection Using Machine Learning

📌 Project Overview

FraudShield AI is a machine learning-based application designed to identify potentially fraudulent credit card transactions. It uses two classification algorithms, Logistic Regression and Random Forest, to detect suspicious transactions and compare model performance.

The project also provides an interactive web interface developed using Streamlit.

🎯 Objectives

Detect potentially fraudulent credit card transactions.

Compare Logistic Regression and Random Forest.

Evaluate models using Accuracy, Precision, Recall, and F1-Score.

Provide an interactive interface for transaction prediction.

📊 Dataset

Dataset: Credit Card Fraud Detection Dataset

Total records: 284,807

Input features: 30

Target column: Class

Class 0: Legitimate transaction

Class 1: Fraudulent transaction

The dataset contains highly imbalanced classes.

🤖 Machine Learning Algorithms

Logistic Regression

Random Forest Classifier

🛠️ Technologies Used

Python

Pandas and NumPy

Scikit-learn

Matplotlib and Seaborn

Streamlit

Joblib

📈 Model Performance

Metric

Logistic Regression

Random Forest

Accuracy

97.55%

99.95%

Precision

6.10%

96.00%

Recall

91.84%

73.47%

F1-Score

11.44%

83.24%

Results are from the held-out test dataset.

✨ Application Features

Interactive dashboard

Model performance comparison

CSV file upload

Fraud prediction using either trained model

Prediction results and transaction counts

Actual vs predicted evaluation when the uploaded CSV includes the Class column

📁 Project Structure

FraudShield_AI/
│
├── dataset/
│   └── creditcard.csv
│
├── main.py
├── app.py
├── logistic_regression_model.pkl
├── random_forest_model.pkl
├── scaler.pkl
├── requirements.txt
└── README.md

⚙️ Installation and Execution

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL
cd FraudShield_AI

2. Create a virtual environment

python -m venv .venv

3. Activate the environment (Windows)

.\.venv\Scripts\Activate.ps1

4. Install dependencies

pip install -r requirements.txt

5. Add the dataset

Place creditcard.csv inside the dataset folder.

6. Run the application

python -m streamlit run app.py

🔮 Future Scope

Improve fraud detection using advanced ensemble techniques.

Tune model thresholds to balance false positives and missed fraud.

Integrate real-time transaction monitoring.

Explore explainable AI techniques.

⚠️ Disclaimer

This project is developed for academic and educational purposes. It is a prototype and is not intended for real-world financial decisions.

👩‍💻 Author

Jyoti Kumari

MCA – AI & IoT
National Institute of Technology, Patnareademe.md: