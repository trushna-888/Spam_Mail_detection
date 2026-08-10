# ============================================================
# SPAM MAIL DETECTION USING MACHINE LEARNING
# PART 1 : IMPORT LIBRARIES & LOAD DATASET
# ============================================================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

print("=" * 60)
print("          SPAM MAIL DETECTION USING ML")
print("=" * 60)

# ------------------------------------------------------------
# LOAD DATASET
# ------------------------------------------------------------

print("\nLoading Dataset...")

data = pd.read_csv("spam.csv", encoding="latin-1")

print("Dataset Loaded Successfully!")

# Keep only required columns
data = data.iloc[:, :2]

data.columns = ["label", "message"]

# ------------------------------------------------------------
# DISPLAY DATASET INFORMATION
# ------------------------------------------------------------

print("\nDataset Shape :", data.shape)

print("\nDataset Columns")
print(data.columns.tolist())

print("\nFirst Five Rows")
print(data.head())

print("\nMissing Values")
print(data.isnull().sum())

# ------------------------------------------------------------
# REMOVE DUPLICATES
# ------------------------------------------------------------

data.drop_duplicates(inplace=True)

print("\nDataset Shape After Removing Duplicates :", data.shape)

print("\nPart 1 Completed Successfully!")
# ============================================================
# PART 2 : DATA PREPROCESSING
# ============================================================

print("\nPreparing Data...")

# ------------------------------------------------------------
# ENCODE TARGET VARIABLE
# spam = 1
# ham = 0
# ------------------------------------------------------------

encoder = LabelEncoder()

data["label"] = encoder.fit_transform(data["label"])

print("\nLabel Encoding")
print("Ham (Not Spam) -> 0")
print("Spam           -> 1")

# ------------------------------------------------------------
# INPUT FEATURES & TARGET
# ------------------------------------------------------------

X = data["message"]
y = data["label"]

print("\nTotal Messages :", len(X))
print("Total Labels   :", len(y))

# ------------------------------------------------------------
# CONVERT TEXT INTO NUMERICAL FEATURES
# ------------------------------------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(stop_words="english")

X = vectorizer.fit_transform(X)

print("\nText Vectorization Completed!")

print("Feature Matrix Shape :", X.shape)

# ------------------------------------------------------------
# TRAIN TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape")
print(X_train.shape)

print("\nTesting Data Shape")
print(X_test.shape)

print("\nPart 2 Completed Successfully!")
# ============================================================
# PART 3 : MODEL TRAINING
# ============================================================

print("\nTraining Machine Learning Model...")

# ------------------------------------------------------------
# IMPORT ALGORITHM
# ------------------------------------------------------------

from sklearn.naive_bayes import MultinomialNB

# ------------------------------------------------------------
# CREATE MODEL
# ------------------------------------------------------------

model = MultinomialNB()

# ------------------------------------------------------------
# TRAIN MODEL
# ------------------------------------------------------------

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

# ------------------------------------------------------------
# TEST MODEL
# ------------------------------------------------------------

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("\nModel Accuracy : {:.2f}%".format(accuracy * 100))

# ------------------------------------------------------------
# SAMPLE PREDICTIONS
# ------------------------------------------------------------

print("\nSample Predictions\n")

for i in range(5):

    actual = "Spam" if y_test.iloc[i] == 1 else "Not Spam"
    predicted = "Spam" if prediction[i] == 1 else "Not Spam"

    print(f"Message {i+1}")
    print("Actual Message Type    :", actual)
    print("Predicted Message Type :", predicted)
    print("-" * 45)

print("\nPart 3 Completed Successfully!")
# ============================================================
# PART 4 : USER INPUT & PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("            SPAM MAIL DETECTION")
print("=" * 60)

print("\nEnter the Message Below\n")

message = input("Message : ")

# ------------------------------------------------------------
# CONVERT MESSAGE TO TF-IDF
# ------------------------------------------------------------

message_vector = vectorizer.transform([message])

# ------------------------------------------------------------
# PREDICT
# ------------------------------------------------------------

prediction = model.predict(message_vector)[0]
probability = model.predict_proba(message_vector)[0]

print("\n" + "-" * 60)
input("Press ENTER to Detect...")
print("-" * 60)

print("\n" + "=" * 60)
print("              PREDICTION RESULT")
print("=" * 60)

if prediction == 1:
    print("\nMessage Type : SPAM")
else:
    print("\nMessage Type : NOT SPAM")

print(f"\nSpam Probability      : {probability[1] * 100:.2f}%")
print(f"Not Spam Probability  : {probability[0] * 100:.2f}%")

# ============================================================
# PART 5 : SAVE TRAINED MODEL
# ============================================================

print("\nSaving Trained Model...")

with open("spam_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model Saved Successfully!")

print("\n" + "=" * 60)
print("            PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nFiles Created Successfully")
print("------------------------------------------")
print("✔ spam_mail_detection.py")
print("✔ spam_model.pkl")

print("\nMachine Learning Algorithm : Multinomial Naive Bayes")
print("Model Accuracy : {:.2f}%".format(accuracy * 100))

print("\nThank You for Using Spam Mail Detection System")
print("=" * 60)