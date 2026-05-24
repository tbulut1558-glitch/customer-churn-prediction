# Customer Churn Prediction

An end-to-end Machine Learning pipeline developed to predict customer churn, built from mathematical foundations using NumPy, and deployed for batch inference on unseen client data.

##  Repository Structure
```text
CUSTOMERCHURN/
│
├── data/
│   ├── customer_churn.csv       # Training and evaluation dataset
│   └── new_customers_1.csv      # Unseen feature data used for inference
│
├── notebooks/
│   └── churn.ipynb              # Data preprocessing, custom ML pipeline & prediction
│
└── README.md                    # Project documentation


Business Understanding:

The goal of this project is to build a predictive framework that flags high-risk accounts based on historical client metrics (Age, Total Purchase, Years, Num Sites, Account Manager). This enables proactive customer retention strategies to mitigate revenue loss.


Custom ML Implementation :

To demonstrate the mathematical foundations of classification algorithms, the Logistic Regression model was implemented completely from scratch using NumPy:
Sigmoid Function: Maps real-valued inputs to probabilities between 0 and 1.
Cost Function: Vectorized binary cross-entropy loss to evaluate model performance.
Gradient Descent: Custom optimization loop running for 1,000 iterations with a learning rate to minimize error weights.


Data Preprocessing Pipeline

Feature Selection: Dropped non-predictive identifiers (Names, Location, Company, Onboard_date) to optimize generalization.
Feature Scaling: Applied StandardScaler to ensure numerical features converge efficiently during Gradient Descent.
Bias Matrix: Manually injected the intercept term (column of ones) into the scaled matrices.


Evaluation & Inference Results

Data Split: 80/20 train-test split configuration.
Test Accuracy: The custom mathematical model achieved a 88.89% Accuracy score on test data.


Production Inference

The trained optimal parameters were applied directly to the unseen new_customers_1.csv dataset. The generated binary churn targets (0 or 1) were appended back to the DataFrame for strategic business output.


How to Run: Clone the repository.Ensure your local workspace mirrors the exact folder structure above.Execute the pipeline:

jupyter notebook notebooks/churn.ipynb