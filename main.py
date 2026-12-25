from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

import pandas as pd

#load the data
data = pd.read_csv('house_predictions.csv')

#print the first 10 rows of the dataset
print(data.head(10))

#split  the dataset into train/test using sklearn
X = data[['Area']]
Y = data['Price']
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

print(X_train)
print(X_test)

#Train linear regression model using sklearn
model = LinearRegression()
#train model
model.fit(X_train,Y_train)
#make predictions
Y_pred = model.predict(X_test)

#evaluate the model using R2 score and mean absolute error
r2 = r2_score(Y_test, Y_pred)

mae = mean_absolute_error(Y_test, Y_pred)

print("R2 Score:", r2)
print("Mean Absolute Error:", mae)

#predict house price based on user input
area = float(input("Enter house area in square feet: "))

predicted_price = model.predict([[area]])

print("Predicted House Price:", predicted_price[0], "Lakhs")