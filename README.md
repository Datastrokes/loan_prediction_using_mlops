# Loan Approval Forcasting

This project predicts loan approval using a machine learning model. It includes data exploration, preprocessing, model selection, and hyperparameter tuning. A Streamlit application is also provided for interactive predictions.

## Project Structure

- **source/data_exploration.ipynb**: Jupyter notebook for initial data analysis and visualization.
- **source/data_preprocessing.py**: Script for cleaning and preparing the data for model training.
- **source/model_selection.py**: Script for comparing different machine learning models.
- **source/hyperparameter_tuning.py**: Script for tuning the hyperparameters of the selected model.
- **source/main.py**: Streamlit application for making predictions.
- **source/data/**: Contains the raw and cleaned datasets.
- **source/mlruns/**: Directory for MLflow experiment tracking.
- **source/model/**: Contains the trained model file.
- **dockerfile**: Dockerfile for containerizing the application.
- **requirements.txt**: List of Python dependencies.

## Getting Started

### Prerequisites

- Python 3.11
- Docker (optional)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/loan-approval-prediction.git
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

1. **Run the Streamlit app:**
   ```bash
   streamlit run source/main.py
   ```
2. **Using Docker:**
   - Build the Docker image:
     ```bash
     docker build -t loan-approval-app .
     ```
   - Run the Docker container:
     ```bash
     docker run -p 8501:8501 loan-approval-app
     ```

## Workflow

1. **Data Exploration**: The `data_exploration.ipynb` notebook is used to understand the data and identify patterns.
2. **Data Preprocessing**: The `data_preprocessing.py` script handles missing values, feature encoding, and other data cleaning tasks.
3. **Model Selection**: The `model_selection.py` script compares the performance of different models (Logistic Regression, Random Forest, SVC, XGBoost) using MLflow for tracking.
4. **Hyperparameter Tuning**: The `hyperparameter_tuning.py` script fine-tunes the best-performing model using GridSearchCV.
5. **Prediction**: The `main.py` Streamlit app loads the trained model and allows users to upload a CSV file to get predictions.

## MLflow

MLflow is used for experiment tracking. To view the MLflow UI, run the following command in the `source` directory:
```bash
mlflow ui
```
