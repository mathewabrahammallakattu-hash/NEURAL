import joblib
import pandas as pd

model=  joblib.load('model.pkl')
x_scaler= joblib.load('x_scaler.pkl')
y_scaler= joblib.load('y_scaler.pkl')


age= float(input("Enter the age: "))
sex = float(input("Enter the sex: "))
cp = float(input("Enter the chest pain type: "))
trestbps = float(input("Enter the resting blood pressure: "))
chol = float(input("Enter the serum cholesterol: "))
fbs = float(input("Enter the fasting blood sugar: "))
restecg = float(input("Enter the resting electrocardiographic results: "))
thalach = float(input("Enter the maximum heart rate achieved: "))
exang = float(input("Enter the exercise induced angina: "))
oldpeak = float(input("Enter the ST depression induced by exercise: "))
slope = float(input("Enter the slope of the peak exercise ST segment: "))
ca = float(input("Enter the number of major vessels colored by fluoroscopy: "))
thal = float(input("Enter the thalassemia code: "))

input_data = [[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]]

input_data_scaled = x_scaler.transform(input_data)

predicted_scaled = model.predict(input_data_scaled)

predicted_hd = y_scaler.inverse_transform(predicted_scaled)

print("Prediction for the input data,",input_data,":", predicted_hd*100,"% chance of having heart disease.")

if predicted_hd >= 0.5:
    print("The patient is likely to have heart disease.")
else:
    print("The patient is unlikely to have heart disease.")
 