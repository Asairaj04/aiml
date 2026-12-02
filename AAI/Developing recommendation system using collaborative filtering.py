import pandas as pd
data = {
'Movie': ['Avatar', 'Titanic', 'Avengers', 'Avatar', 'Titanic', 'Avengers'],
'User': ['A', 'A', 'A', 'B', 'B', 'B'],
'Rating': [5, 4, 3, 4, 5, 5]
}
df = pd.DataFrame(data)
table = df.pivot(index='User', columns='Movie', values='Rating')
user = input("Enter user (A or B): ")
ratings = table.drop(index=user).mean()
recommended = ratings.idxmax()
print("Recommended Movie:", recommended)