# Advanced SMS Spam Detection NLP

An end-to-end NLP project that detects whether an SMS message is **Spam** or **Ham** using text preprocessing, TF-IDF vectorization, multiple machine learning models, explainability, and a Streamlit dashboard.

## Features

* SMS spam/ham classification
* Text cleaning and NLP preprocessing
* TF-IDF feature extraction
* Multiple ML model comparison
* Best model selection using F1-score
* Streamlit web dashboard
* WordCloud visualizations
* Confusion matrix
* ROC curve
* LIME explainability

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* NLTK
* TextBlob
* Matplotlib
* Seaborn
* WordCloud
* LIME
* Streamlit
* Joblib

## Model Performance

| Model               | Accuracy | Precision | Recall | F1 Score |
| ------------------- | -------: | --------: | -----: | -------: |
| Naive Bayes         |   97.75% |      100% | 83.33% |   90.91% |
| Logistic Regression |   94.52% |    95.88% | 62.00% |   75.30% |
| SVM                 |   98.02% |    97.06% | 88.00% |   92.30% |
| Random Forest       |   97.66% |      100% | 82.67% |   90.51% |

**Best Model:** SVM

## Project Structure

```text
Advanced-Spam-Detection-NLP/
│
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── images/
├── models/
├── outputs/
│   ├── figures/
│   └── reports/
├── src/
│   └── scripts/
├── README.md
├── requirements.txt
└── .gitignore
```

## Screenshots

### Dashboard Home

![Dashboard Home](images/dashboard_home.png)

### Prediction Result

![Prediction Result](images/prediction_result.png)

### Model Comparison

![Model Comparison](images/model_comparison.png)

### Visualizations

![Visualizations 1](images/visualizations_1.png)

![Visualizations 2](images/visualizations_2.png)

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/Advanced-Spam-Detection-NLP.git
cd Advanced-Spam-Detection-NLP
```

### 2. Create virtual environment

```bash
py -3.11 -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
python -m streamlit run app/app.py
```

## Main Workflow

```text
Dataset
↓
Data Cleaning
↓
EDA
↓
Text Preprocessing
↓
TF-IDF Vectorization
↓
Machine Learning Models
↓
Model Evaluation
↓
Explainability
↓
Streamlit Dashboard
```

## Results

The SVM model performed best with an accuracy of **98.02%** and an F1-score of **92.30%**.

## Future Enhancements

* Add LSTM deep learning model
* Add BERT transformer model
* Add SHAP explainability
* Deploy app online
* Add email spam dataset support

## Author

**Vignesh Gonda**

## 🌐 Live Demo

🔗 **Try the application here:**

https://advanced-spam-detection-nlp-reqzpwzcfjb6lh8bmeqmee.streamlit.app/

