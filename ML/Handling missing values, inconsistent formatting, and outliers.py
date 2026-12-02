import pandas as pd
df = pd.read_csv("data.csv")
print("Original Data:")
print(df)
df.columns = df.columns.str.strip()
df = df.drop_duplicates()
df.fillna(df.median(numeric_only=True), inplace=True)
for col in df.select_dtypes(include="number"):
Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1
df = df[(df[col] >= Q1 - 1.5 * IQR) &
(df[col] <= Q3 + 1.5 * IQR)]
df.to_csv("cleaned_data.csv", index=False)
print("\nData cleaned successfully!")
print(df.head())
