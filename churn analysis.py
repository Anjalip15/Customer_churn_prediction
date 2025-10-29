import pandas as pd
import numpy as np
data=pd.read_csv("Telco_Customer_Churn_Dataset  (1).csv")
print(data.head)
data.info()
data.describe()
data.isnull().sum()
data.fillna(data.median (numeric_only=True),inplace=True)
data.fillna(data.mode().iloc[0],inplace=True)
data.info()
from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
for col in data.select_dtypes(include='object').columns:
    data[col]=le.fit_transform(data[col])
    print(data.head())
    print(data.info())
from sklearn.model_selection import train_test_split
x=data.drop('Churn',axis=1)
y=data['Churn']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=43)
print(x_train.shape,x_test.shape)
# print(data.head)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)
selected_features = ['tenure','Contract','MonthlyCharges',
                     'PaymentMethod','PaperlessBilling','InternetService']
from sklearn.preprocessing import LabelEncoder
categorical_cols = ['Contract', 'PaymentMethod', 'PaperlessBilling', 'InternetService']

le = LabelEncoder()
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])
from sklearn.model_selection import train_test_split
x = data[selected_features]
y= data['Churn']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=43)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100, random_state=42, max_depth=6)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print(y_pred[:10])  # first 10 predictions

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
data = pd.read_csv("Telco_Customer_Churn_Dataset  (1).csv")


categorical_cols = ['Contract', 'PaymentMethod', 'PaperlessBilling', 'InternetService', 'Churn']
le = LabelEncoder()
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

selected_features = ['tenure','Contract','MonthlyCharges','PaymentMethod','PaperlessBilling','InternetService']
x = data[selected_features]
y = data['Churn']


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=43)


model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=6)
model.fit(x_train, y_train)


y_pred = model.predict(x_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

print("\nClassification Report:\n", classification_report(y_test, y_pred))
