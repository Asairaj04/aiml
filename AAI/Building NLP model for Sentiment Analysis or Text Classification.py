from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
reviews = [
"good phone", "amazing product","excellent camera",
"very good phone", "bad phone", "worst product", "poor camera", "not good",
"not excellent"]
labels = [
"positive", "positive", "positive", "positive", "negative", "negative", "negative",
"negative", "negative"]
model = make_pipeline(
TfidfVectorizer(ngram_range=(1, 2)),
LogisticRegression())
model.fit(reviews, labels)
revw=input("Enter the review here: ")
print(model.predict([revw]))