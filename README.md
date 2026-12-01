# MediCare AI – Personalized Healthcare & Medicine Recommendation System

## 1. Project Overview

MediCare AI is a machine-learning-based healthcare demonstration project developed using Python, Flask, and MySQL.

The application collects basic patient information and symptoms, processes the input using a Machine Learning model, and generates an experimental disease-category prediction.

The project demonstrates the integration of Machine Learning, database management, backend development, and web technologies in a healthcare-related application.

**Important:** This project uses a synthetic healthcare dataset. Its predictions are experimental and must not be used for medical diagnosis or treatment decisions. It does not provide clinically validated medicine recommendations.

## 2. Project Objectives

- Develop a web-based healthcare demonstration application.
- Apply Machine Learning techniques to symptom-based data.
- Generate experimental disease-category predictions.
- Store patient information and prediction records in MySQL.
- Display patient records through a dashboard.
- Understand the integration of Python, Machine Learning, Flask, and databases.

## 3. Key Features

- Patient information input.
- Symptom-based disease prediction.
- Random Forest classification model.
- Automated data preprocessing.
- Flask-based web application.
- MySQL database integration.
- Patient record management.
- Interactive dashboard.
- Individual patient details page.
- Input validation and error handling.
- Experimental model score display.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Web application framework |
| Scikit-learn | Machine Learning |
| Random Forest | Classification algorithm |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Joblib | Model serialization |
| MySQL | Database management |
| HTML | Web page structure |
| CSS | Web page styling |
| Matplotlib | Data visualization |

## 5. Machine Learning Model

The project uses a Random Forest Classifier with a preprocessing pipeline.

### Model Configuration

- Algorithm: Random Forest Classifier
- Number of estimators: 200
- Maximum depth: 20
- Minimum samples per leaf: 2
- Random state: 42

### Data Preprocessing

- Numerical missing-value handling using median imputation.
- Categorical missing-value handling using most-frequent imputation.
- Categorical feature encoding using OneHotEncoder.
- Feature preprocessing using ColumnTransformer.

The model is trained using a synthetic healthcare dataset.

Model performance on synthetic test data does not establish clinical accuracy or real-world medical reliability.

## 6. Project Structure

```text
medicare/
│
├── app.py
├── db_config.py
├── preprocess.py
├── train_model.py
│
├── best_model.pkl
├── disease_encoder.pkl
├── medicine_database.pkl
│
├── Cleaned_Dataset.csv
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── dataset/
│   ├── MediCare_120K_Dataset.csv
│   ├── eda_analysis.py
│   └── eda_outputs/
│
├── templates/
│   ├── index.html
│   ├── dashboard.html
│   └── patient_details.html
│
└── test files/
```

**Note:** `best_model.pkl` is generated locally by running the training script. It is excluded from the Git repository because of its large size.

## 7. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd medicare
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL.

### Step 2: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables

Create a `.env` file in the project root folder.

Use `.env.example` as a reference.

Add your own local MySQL credentials:

```text
DB_HOST=localhost
DB_USER=your_mysql_username
DB_PASSWORD=your_mysql_password
DB_NAME=medicare_db
```

Never upload your actual `.env` file or database password to GitHub.


## 8. Application Screenshots

### Home Page
![MediCare AI Home Page](screenshots/home.png)

### Dashboard
![MediCare AI Dashboard](screenshots/dashboard.png)

### Patient Details
![Patient Details](screenshots/patient_details.png)

### Experimental Prediction Result
![Prediction Result](screenshots/prediction.png)


### Step 5: Configure MySQL Database

Open MySQL Workbench and create the database:

```sql
CREATE DATABASE medicare_db;
```

Configure the required tables:

- patients
- symptom_records
- predictions

Use the project's database setup scripts or SQL definitions to create the tables before running the application.

### Step 6: Train the Machine Learning Model

The trained model file is not included in the Git repository because of its large size.

Generate it locally using:

```bash
python train_model.py
```

This creates:

```text
best_model.pkl
```

The model is trained using:

```text
dataset/MediCare_120K_Dataset.csv
```

### Step 7: Run the Flask Application

Start the application:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## 8. Database Design

The application uses MySQL to store patient and prediction information.

### Main Database Tables

**1. Patients**

Stores patient information such as age, gender, blood pressure category, glucose category, and allergy status.

**2. Symptom Records**

Stores patient symptoms and symptom duration.

**3. Predictions**

Stores the predicted disease category, model score, and prediction details.

## 9. Testing and Validation

The project includes testing for:

- Database connectivity.
- Valid patient input.
- Invalid age values.
- Symptom validation.
- Categorical input validation.
- Patient record retrieval.
- Dashboard loading.
- Application health status.
- Invalid patient ID handling.

## 10. Future Enhancements

- Improved machine learning model evaluation.
- More comprehensive data validation.
- Secure user authentication and authorization.
- Improved dashboard visualizations.
- Cloud deployment.
- Better reporting and analytics.
- Integration with clinically validated data under appropriate medical and privacy oversight.

## 11. Learning Outcomes

Through this project, the following concepts are demonstrated:

- Python programming.
- Machine Learning model development.
- Data preprocessing.
- Flask backend development.
- MySQL database connectivity.
- CRUD operations.
- Frontend and backend integration.
- API development and testing.
- Git and GitHub project management.

## 12. Disclaimer

MediCare AI is an academic and demonstration project.

It uses synthetic healthcare data and produces experimental machine-learning predictions. It is not a medical device, does not provide clinically validated medicine recommendations, and must not replace professional medical advice, diagnosis, or treatment.

## 13. Author

**Project Name:** MediCare AI – Personalized Healthcare & Medicine Recommendation System

**Project Type:**  Machine Learning Project

**Technologies:** Python, Flask, Machine Learning, Scikit-learn, MySQL, HTML, CSS