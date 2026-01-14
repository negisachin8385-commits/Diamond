import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn. decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn. metrics import accuracy_score
from sklearn. metrics import precision_score
from sklearn. metrics import recall_score
from sklearn. metrics import f1_score
from sklearn. metrics import confusion_matrix
import joblib

df=pd.read_csv("Diamond Price Prediction.csv")
print(df)

# first five rows
print('----------first five rows------------')
print(df.head())

# last five rows
print('---------------last five rows---------')
print(df.tail())

# info
print("------------information----------------")
print(df.info())

# describe
print('--------------describe-------------')
print(df.describe())

# check missing values
print('----------------check missing values-----------')
print(df.isnull().sum())

# check duplicate values
print('-------------check duplicate values-----------')
print(df.duplicated().sum())
df=df.drop_duplicates()


# recheck duplicate values
print('-------------recheck duplicate values---------')
print(df.duplicated().sum())

# handle categorical values
print('-------------handle categorical values-----------')
le=LabelEncoder()
df['Cut(Quality)']=le.fit_transform(df['Cut(Quality)'])
print(df['Cut(Quality)'])

df['Color']=le.fit_transform(df['Color'])
print(df['Color'])

df['Clarity']=le.fit_transform(df['Clarity'])
print(df['Clarity'])

# split data into features and target variables
print('--------------split data into features and target variables--------')
x=df.drop('Price(in US dollars)',axis=1)
print(x)

y=df['Price(in US dollars)']
print(y)

# Normaliztion
print('---------normalization--------')
sc=StandardScaler()
xsc=sc.fit_transform(x)
print(xsc)

# Feature extration
print('-----------features extration--------')
pca=PCA(n_components=None)
xpc=pca.fit_transform(xsc)
print(xpc)

# split data into training and testing
print('-----------split data into training and testing------------')
x_train,x_test,y_train,y_test=train_test_split(xpc,y, shuffle=True, train_size=0.8, random_state=42,)

print("x_train",x_train)
print("x_train.shape",x_train.shape)
print("x_test.shape",x_test.shape)
print("y_train.shape",y_train.shape)
print('y_test.shape',y_test.shape)


# model training
print('----------model training----------')
model=LogisticRegression()
model.fit(x_train,y_train)

y_predict=model.predict(x_test)
print(y_predict)

# model testing
print('----------------model testing-------------')
accuracy=accuracy_score(y_test,y_predict)
print(accuracy*100)

precision=precision_score(y_test,y_predict)
print(precision)

recall=recall_score(y_test,y_predict)
print(recall)

f1=f1_score(y_test,y_predict)
print(f1)

confusion=confusion_matrix(y_test,y_predict)
print(confusion)

joblib.dump(model,"./models/model.pkl")
print("model successfully saved")