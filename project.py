import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_curve, auc

# ---------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------
data = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
data.columns = ["label", "text"]
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# ---------------------------------------------------
# 2. Train-Test Split
# ---------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42
)

# ---------------------------------------------------
# 3. Feature Extraction
# ---------------------------------------------------
# Bag of Words
bow = CountVectorizer(stop_words="english")
X_train_bow = bow.fit_transform(X_train)
X_test_bow = bow.transform(X_test)

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ---------------------------------------------------
# 4. Multinomial Naive Bayes
# ---------------------------------------------------
mnb = MultinomialNB()
mnb.fit(X_train_tfidf, y_train)
y_pred_mnb = mnb.predict(X_test_tfidf)

# ---------------------------------------------------
# 5. Gaussian Naive Bayes
# ---------------------------------------------------
gnb = GaussianNB()
gnb.fit(X_train_tfidf.toarray(), y_train)
y_pred_gnb = gnb.predict(X_test_tfidf.toarray())

# ---------------------------------------------------
# 6. Evaluation Function
# ---------------------------------------------------
def evaluate(y_true, y_pred, model_name):
    print(f"\n{model_name}")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1 Score :", f1_score(y_true, y_pred))

evaluate(y_test, y_pred_mnb, "Multinomial Naive Bayes")
evaluate(y_test, y_pred_gnb, "Gaussian Naive Bayes")

# ---------------------------------------------------
# 7. Confusion Matrix (Multinomial NB)
# ---------------------------------------------------
cm = confusion_matrix(y_test, y_pred_mnb)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Multinomial Naive Bayes")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------------------------------------------------
# 8. ROC Curve
# ---------------------------------------------------
y_prob = mnb.predict_proba(X_test_tfidf)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label="AUC = %.2f" % roc_auc)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# ---------------------------------------------------
# 9. Real-World Testing
print("\n===== Spam Detection =====")
user_mail = input("Enter the email/message to check: ")

# Convert user input to vector
user_vec = tfidf.transform([user_mail])

# Predict
prediction = mnb.predict(user_vec)[0]
probability = mnb.predict_proba(user_vec)[0][1]

# Output result
print("\nResult:")
if prediction == 1:
    print("🚨 SPAM MAIL")
else:
    print("✅ NOT SPAM")

print(f"Spam Probability: {probability:.2f}")
