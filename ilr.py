import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ds = pd.read_csv('petrol_consumption.csv')
ds.head()
ds.describe()
x = ds[['Petrol_tax', 'Average_income', 'Paved_Highways', 'Population_Driver_licence(%)']]
y = ds['Petrol_Consumption']

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression
r = LinearRegression()

r.fit(x_train, y_train)

coeff_df = pd.DataFrame(r.coef_, x.columns, columns=['Coefficient'])
y_pred = r.predict(x_test)
df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})

from sklearn import metrics
plt.plot(metrics.mean_absolute_error(y_test, y_pred), color='blue', marker='o')
plt.show()
plt.plot(metrics.mean_squared_error(y_test, y_pred), color='red', marker='s')
plt.show()
plt.plot(np.sqrt(metrics.mean_squared_error(y_test, y_pred)), color='green', marker='^')
plt.show()