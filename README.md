# Spam Email Detection using Naive Bayes

## 📌 Project Overview
Email spam detection is a crucial application of Natural Language Processing (NLP) that helps identify unsolicited and malicious messages.  
This project implements a **Spam Email Detection System** using **Naive Bayes classifiers** to classify emails as **Spam** or **Not Spam (Ham)** based on their textual content.

The system uses text vectorization techniques such as **Bag of Words (BoW)** and **TF-IDF**, followed by machine learning models to achieve accurate classification.

---

## 🎯 Objectives
- To preprocess and analyze email text data
- To convert textual data into numerical features
- To train and evaluate Naive Bayes classifiers
- To classify user-entered emails as spam or non-spam

---

## 🗂️ Dataset
- **Dataset Name:** spam.csv  
- **Source:** SMS Spam Collection Dataset  
- **Attributes:**
  - `v1` → Label (`spam` or `ham`)
  - `v2` → Email/Text message content

---

## ⚙️ Technologies Used
- **Programming Language:** Python  
- **Libraries & Frameworks:**
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scikit-learn

---

## 🧠 Machine Learning Models
- **Multinomial Naive Bayes**
- **Gaussian Naive Bayes**

---

## 🔍 Feature Extraction Techniques
- Bag of Words (CountVectorizer)
- TF-IDF (Term Frequency–Inverse Document Frequency)

---

## 📊 Model Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve & AUC Score

---

## 🧪 Project Workflow
1. Load and preprocess the dataset  
2. Split data into training and testing sets  
3. Extract text features using TF-IDF  
4. Train Naive Bayes models  
5. Evaluate model performance  
6. Test the system using real-world email input  

---

## 🧑‍💻 User Input Prediction
The system allows users to enter a custom email message and predicts whether it is **Spam** or **Not Spam** using the trained model.

**Example Input:**
Congratulations! You have won a free mobile recharge. Click now to claim.


**Output:**
SPAM


---

## 📁 Project Structure
├── spam.csv
├── spam_detection.py
├── README.md


---

## ▶️ How to Run the Project
1. Install required libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
Place spam.csv in the project directory

Run the Python file:

python spam_detection.py
✅ Results
The Multinomial Naive Bayes model achieves high accuracy and performs effectively in identifying spam messages based on textual patterns.

📌 Conclusion
This project demonstrates how machine learning and NLP techniques can be applied to solve real-world problems such as email spam detection. The use of Naive Bayes classifiers provides an efficient and interpretable solution for text classification tasks.