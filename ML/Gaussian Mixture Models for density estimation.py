import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
X = np.array([
[2, 40], [3, 45], [4, 50], [5, 55],
[7, 75], [8, 80], [9, 85], [10, 90]
])
model = GaussianMixture(n_components=2, random_state=42)
model.fit(X)
clusters = model.predict(X)
density = model.score_samples(X)
print("Clusters:", clusters)
print("Density:", density)
plt.scatter(X[:, 0], X[:, 1], c=clusters)
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Gaussian Mixture Model")
plt.show()