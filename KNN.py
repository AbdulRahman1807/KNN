import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import joblib

df = pd.read_csv('KNN/cancer.csv')
print(df)
print(df.columns)

sns.heatmap(df.corr(),cmap='Oranges',annot=True)
plt.show()

x=df.drop('diagnosis',axis=1)
y=df['diagnosis']


scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_scaled,y,test_size=0.2,random_state=42)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(x_train,y_train)

y_pred = model.predict(x_test)
print('Confusion Matrix\n:',confusion_matrix(y_test,y_pred))
print('\n\nClassification Report:\n',classification_report(y_test,y_pred))

joblib.dump(model,'model.pkl')
joblib.dump(scaler, 'scaler.pkl')