import pandas
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error,r2_score
data={'hours_study':[1,2,3,4,5,6,7,8],
'Attendance':[50,55,60,65,70,74,80,82], 'prvious_marks':[55,56,60,65,69,74,77,80],
'Age':[15,16,14,15,13,17,18,20], 'marks':[30,35,40,45,50,55,60,65]}
df=pandas.DataFrame(data)
print(df.head())
x=df[['hours_study','Attendance','prvious_marks','Age']]
y=df['marks']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)
model=Lasso(alpha=0.1)
model.fit(x_train,y_train)
print("Intercept:",model.intercept_)
print("coefficient:",model.coef_)
y_pred=model.predict(x_test)
mean=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print("mean_squared_error:",mean)
print("r2_score:",r2)