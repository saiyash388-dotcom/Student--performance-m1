import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("student_performance.csv")
print(df.describe())
print(df.isnull().sum())

plt.figure(figsize=(8,5))
sns.histplot(df["final_exam_score"], kde=True)
plt.title("Distribution of Final Exam Scores")
plt.tight_layout()
plt.savefig("final_score_distribution.png", dpi=200)
plt.close()

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="study_hours_per_day", y="final_exam_score")
plt.title("Study Hours vs Final Exam Score")
plt.tight_layout()
plt.savefig("study_vs_score.png", dpi=200)
plt.close()

plt.figure(figsize=(9,7))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_matrix.png", dpi=200)
plt.close()

print("EDA charts saved.")
