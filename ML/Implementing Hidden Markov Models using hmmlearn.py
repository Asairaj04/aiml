import numpy as np
from hmmlearn import hmm
X = np.array([[18], [20], [19], [21], [17],
[22], [20], [18], [19], [21],])
model = hmm.GaussianHMM(n_components=2,n_iter=100,random_state=42)
model.fit(X)
states = model.predict(X)
means = model.means_.flatten()
cool_state = np.argmin(means)
hot_state = np.argmax(means)
weather = {cool_state: "Cool Weather",hot_state: "Hot Weather"}
print("Total Temperature Records:", len(X))
print("\nLearned Weather Conditions:")
print("Cool Weather Average:", round(means[cool_state], 2), "°C")
print("Hot Weather Average:", round(means[hot_state], 2), "°C")
print("\nTemperature Analysis:")
for temp, state in zip(X.flatten(), states):
    print(temp, "°C =", weather[state])
user_temps = []
for i in range(0, 2):
        a = int(input("Enter temperature: "))
user_temps.append([a])
test = np.array(user_temps)
new_states = model.predict(test)
print("\nNEW TEMPERATURE PREDICTIONS:")
for temp, state in zip(test.flatten(), new_states):
    print(temp, "°C =", weather[state])