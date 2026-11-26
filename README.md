# 🍽️ Restaurant Sentiment Analysis

A Machine Learning web application that predicts whether a restaurant review expresses a **Positive** or **Negative** sentiment.

Users can enter their restaurant experience and instantly receive a sentiment prediction with confidence scores.

## 🚀 Live Demo

[Try Restaurant Sentiment Analysis](https://ml-project-sentimental.streamlit.app/)

## 📌 Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to analyze restaurant reviews.

The model processes review text, converts it into numerical features using CountVectorizer, and predicts the sentiment using Logistic Regression.

## ✨ Features

- Enter custom restaurant reviews.
- Predict Positive or Negative sentiment.
- Display prediction confidence scores.
- Clear the review input and analyze another review.
- Simple and interactive web interface.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Natural Language Processing (NLP)
- CountVectorizer
- Logistic Regression
- Streamlit
- Joblib

## 📊 Model Performance

The project evaluated four model combinations:

| Model | Accuracy |
|---|---:|
| CountVectorizer + Logistic Regression | 84.5% |
| TF-IDF + Logistic Regression | 84.0% |
| CountVectorizer + Naive Bayes | 81.5% |
| TF-IDF + Naive Bayes | 81.0% |

**Selected Model:** CountVectorizer + Logistic Regression

Accuracy was measured using a held-out test dataset.

## 📁 Project Structure

```text
ML_Project/
│
└── sentimental/
    ├── app.py
    ├── project1.ipynb
    ├── sentiment_model.pkl
    ├── sentiment_vectorizer.pkl
    └── requirements.txt
```

## ⚙️ Run Locally

1. Clone the repository:

```bash
git clone https://github.com/anjumaAlam/ML_Project.git
```

2. Navigate to the project folder:

```bash
cd ML_Project/sentimental
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## 📚 Dataset

Dataset: Restaurant Reviews (1,000 reviews)

Source: `KarthikaRajagopal/Restaurant_Reviews.tsv` on Hugging Face.

## 🎯 Learning Outcomes

Through this project, I practiced:

- Text preprocessing and feature extraction.
- Training and evaluating classification models.
- Comparing different ML algorithms.
- Saving and loading trained models using Joblib.
- Building an interactive application with Streamlit.
- Deploying a Machine Learning application online.

## 👩‍💻 Author

**Anjuma Alam**

[GitHub](https://github.com/anjumaAlam)

---

⭐ If you find this project interesting, feel free to explore the repository!
