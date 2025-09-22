# 📧 Spam Mail Classifier

A machine learning project that classifies email messages as **Spam** or **Not Spam** using Python and scikit-learn.

## 🚀 Features
- Preprocesses raw text (removes stopwords, punctuation, and converts to lowercase)
- Vectorizes text using **TF-IDF**
- Trains a **Naive Bayes** classifier
- Achieves >95% accuracy on test data
- Simple CLI interface (or add a Flask web UI)

## 🛠 Tech Stack
- **Languages:** Python
- **Libraries:** Pandas, Scikit-learn, Numpy
- **Model:** Multinomial Naive Bayes

## 📊 Dataset
- Dataset used: [SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)  
(You can download `SMSSpamCollection` and place it in project folder)

## 🖥 Run Locally

1. Clone the project
```bash
git clone https://github.com/your-username/spam-classifier.git
cd spam-classifier
```

2. Install dependencies
```bash
pip install pandas scikit-learn
```

3. Run the script
```bash
python spam_classifier.py
```

Enter a sample message to test

## 🌐 Future Improvements

- Build a Flask/Streamlit web app for live predictions
- Deploy on Render/Heroku for public demo
