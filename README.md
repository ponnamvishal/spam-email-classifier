# 📧 Spam Email Classifier using Machine Learning

This project is a simple **Spam Email Classifier** built using **Python** and **Machine Learning**.  
It classifies email/SMS messages as **Spam** or **Not Spam (Ham)** using Natural Language Processing techniques.

## 🚀 Features
- Text preprocessing using NLP
- TF-IDF vectorization
- Spam classification using Naive Bayes
- Real-time user input prediction
- High accuracy on test data

## 🛠️ Technologies Used
- Python
- Pandas, NumPy
- NLTK
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes

## 📂 Project Structure
spam-email-classifier/
│
├── dataset/
│   └── spam.csv
├── spam_classifier.py
├── requirements.txt
└── README.md

## 📊 Dataset
SMS Spam Collection Dataset  
Contains labeled messages as **spam** or **ham**.

## ⚙️ How It Works
1. Load and clean the dataset
2. Remove stopwords and special characters
3. Convert text into numerical features using TF-IDF
4. Train a Naive Bayes classifier
5. Predict whether a new message is spam or not

## ▶️ How to Run
pip install -r requirements.txt
python spam_classifier.py

## ✅ Sample Output
Enter an email message:
Congratulations! You won a free prize
Prediction: SPAM

## 🎯 Conclusion
This project demonstrates how machine learning and NLP can be applied to real-world problems like spam detection with high accuracy.
