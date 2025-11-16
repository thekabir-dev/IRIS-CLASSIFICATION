import pandas as pd
from sklearn.linear_model import LogisticRegression
iris_data = pd.read_csv("G:\\tasks\\task1\\IRIS.csv")
x = iris_data.drop(columns=['species'])
y = iris_data['species']
model = LogisticRegression(max_iter=200, solver='lbfgs')
model.fit(x, y)
new_sample = pd.DataFrame([[4.6, 3.2, 1.5, 0.2]], columns=x.columns)
predictions = model.predict(new_sample)
print(predictions)
