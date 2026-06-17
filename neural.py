import pandas as pd
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import  accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


data = pd.read_csv("heart.csv")
data = data.drop_duplicates()
print("Missing Values =")
print(data.isnull().sum())

label_encoder = LabelEncoder()
data["thal"] = label_encoder.fit_transform(data["thal"])
x = data.drop("target", axis=1)
y = data[["target"]]

x_scaler = StandardScaler()
x_scaled = x_scaler.fit_transform(x)

x_train,x_test,y_train,y_test = train_test_split(x_scaled, y,test_size=0.2, random_state=42)

model = Sequential(
    [
        Dense(13, activation='relu',input_shape =(x_train.shape[1],)),
        Dense(13, activation='relu'),
        Dense(13, activation='relu'),
        Dense(1, activation='sigmoid')

    ]
)


model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
model.fit(x_train, y_train,epochs=50)

y_pred = model.predict(x_test)
y_pred_bin = (y_pred>0.5).astype(int)
accuracy = accuracy_score(y_test, y_pred_bin)
print("Accuracy =", accuracy)

joblib.dump(model, "model.pkl")
joblib.dump(x_scaler, "x_scaler.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")