
import pandas as pd
df = pd.read_csv("ratings.csv")
print(df['movie_id'].value_counts())
print(df['user_id'].value_counts())