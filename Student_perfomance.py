# STUDENT GRADE AND PERFORMANCE ANALYTICS
# Capstone Project - Data Science

# 1. Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# 2. Create Student Dataset

data = {
    'Student_ID': range(101, 121),

    'Name': [
        'Aarav', 'Riya', 'Rahul', 'Priya', 'Aman',
        'Sneha', 'Karan', 'Ananya', 'Arjun', 'Neha',
        'Ishaan', 'Meera', 'Kabir', 'Diya', 'Rohan',
        'Tanya', 'Vivaan', 'Simran', 'Aditya', 'Pooja'
    ],

    'Maths': [
        85, 72, 45, 90, 65, 88, 55, 78, 92, 60,
        76, 82, 49, 95, 68, 73, 87, 58, 91, 80
    ],

    'Python': [
        90, 80, 50, 95, 70, 85, 60, 82, 96, 65,
        79, 88, 55, 97, 72, 76, 89, 62, 94, 84
    ],

    'Data_Science': [
        88, 75, 48, 92, 68, 90, 58, 80, 94, 62,
        81, 86, 52, 96, 70, 78, 91, 60, 93, 83
    ],

    'Computer_Science': [
        92, 78, 55, 94, 72, 87, 62, 85, 91, 67,
        83, 90, 58, 98, 74, 80, 93, 65, 95, 86
    ],

    'Web_Development': [
        80, 85, 60, 89, 75, 92, 65, 88, 95, 70,
        85, 91, 63, 94, 78, 82, 90, 68, 97, 88
    ]
}

df = pd.DataFrame(data)

subjects = [
    'Maths',
    'Python',
    'Data_Science',
    'Computer_Science',
    'Web_Development'
]


# 3. Save Dataset

df.to_csv('students.csv', index=False)


# 4. Data Cleaning

print("\n========== DATA CLEANING ==========")

print("\nMissing Values:")
print(df.isnull().sum())

df[subjects] = df[subjects].fillna(
    df[subjects].mean()
)

df.drop_duplicates(inplace=True)

print("\nDataset cleaned successfully!")


# 5. Exploratory Data Analysis

print("\n========== DATASET INFORMATION ==========")

print(df.head())
print("\nDataset Shape:", df.shape)

print("\nStatistical Summary:")
print(df.describe())


# 6. Calculate Total and Percentage

df['Total_Marks'] = df[subjects].sum(axis=1)

df['Percentage'] = (
    df['Total_Marks'] / len(subjects)
)


# 7. Grade Calculation

def calculate_grade(percentage):

    if percentage >= 90:
        return 'A+'

    elif percentage >= 80:
        return 'A'

    elif percentage >= 70:
        return 'B'

    elif percentage >= 60:
        return 'C'

    elif percentage >= 50:
        return 'D'

    else:
        return 'F'


df['Grade'] = df['Percentage'].apply(
    calculate_grade
)


# 8. Pass and Fail Analysis

df['Result'] = np.where(
    df[subjects].ge(40).all(axis=1),
    'Pass',
    'Fail'
)


# 9. Performance Categories

def performance_level(percentage):

    if percentage >= 85:
        return 'Excellent'

    elif percentage >= 70:
        return 'Good'

    elif percentage >= 50:
        return 'Average'

    else:
        return 'Needs Improvement'


df['Performance_Level'] = (
    df['Percentage'].apply(performance_level)
)


# 10. Top Performing Students

print("\n========== TOP STUDENTS ==========")

top_students = df.sort_values(
    by='Percentage',
    ascending=False
)

print(
    top_students[
        ['Name', 'Percentage', 'Grade']
    ].head(5)
)


# 11. Subject-wise Analysis

print("\n========== SUBJECT ANALYSIS ==========")

subject_average = df[subjects].mean()

print(subject_average)

best_subject = subject_average.idxmax()
weak_subject = subject_average.idxmin()

print("\nBest Performing Subject:", best_subject)
print("Lowest Average Subject:", weak_subject)


# 12. Overall Statistics

print("\n========== OVERALL STATISTICS ==========")

print("Total Students:", len(df))

print("Class Average:",
      round(df['Percentage'].mean(), 2), "%")

print("Highest Percentage:",
      df['Percentage'].max(), "%")

print("Lowest Percentage:",
      df['Percentage'].min(), "%")

print("Pass Students:",
      (df['Result'] == 'Pass').sum())

print("Fail Students:",
      (df['Result'] == 'Fail').sum())


# 13. Grade Distribution

print("\n========== GRADE DISTRIBUTION ==========")

print(df['Grade'].value_counts())


# 14. Identify Students Needing Improvement

print("\n========== STUDENTS NEEDING IMPROVEMENT ==========")

weak_students = df[
    (df['Percentage'] < 60) |
    (df[subjects].lt(40).any(axis=1))
]

print(
    weak_students[
        ['Name', 'Percentage', 'Grade']
    ]
)


# 15. Visualization 1 - Student Performance

plt.figure(figsize=(12, 6))

plt.bar(
    df['Name'],
    df['Percentage']
)

plt.title('Student Performance Analysis')
plt.xlabel('Students')
plt.ylabel('Percentage')

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('student_performance.png')
plt.show()


# 16. Visualization 2 - Subject Average

plt.figure(figsize=(10, 6))

sns.barplot(
    x=subject_average.index,
    y=subject_average.values
)

plt.title('Subject-wise Average Marks')
plt.xlabel('Subjects')
plt.ylabel('Average Marks')

plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('subject_analysis.png')
plt.show()


# 17. Visualization 3 - Grade Distribution

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x='Grade',
    order=['A+', 'A', 'B', 'C', 'D', 'F']
)

plt.title('Grade Distribution')
plt.xlabel('Grades')
plt.ylabel('Number of Students')

plt.tight_layout()
plt.savefig('grade_distribution.png')
plt.show()


# 18. Visualization 4 - Correlation Heatmap

plt.figure(figsize=(10, 7))

sns.heatmap(
    df[subjects].corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title('Subject Correlation Analysis')

plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()


# 19. Machine Learning - Student Clustering

print("\n========== STUDENT CLUSTERING ==========")

scaler = StandardScaler()

scaled_data = scaler.fit_transform(
    df[subjects]
)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df['Performance_Cluster'] = (
    kmeans.fit_predict(scaled_data)
)

print(
    df[
        ['Name', 'Percentage', 'Performance_Cluster']
    ]
)


# 20. Cluster Visualization

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x='Maths',
    y='Python',
    hue='Performance_Cluster',
    palette='viridis',
    s=100
)

plt.title('Student Performance Clustering')
plt.xlabel('Maths Marks')
plt.ylabel('Python Marks')

plt.tight_layout()
plt.savefig('student_clustering.png')
plt.show()


# 21. Generate Final CSV Report

df.to_csv(
    'Student_Performance_Report.csv',
    index=False
)


# 22. Final Project Summary

print("\n======================================")
print(" STUDENT PERFORMANCE ANALYTICS REPORT")
print("======================================")

print("Total Students:", len(df))

print("Average Percentage:",
      round(df['Percentage'].mean(), 2), "%")

print("Best Subject:", best_subject)

print("Weakest Subject:", weak_subject)

print("Pass Percentage:",
      round((df['Result'] == 'Pass').mean() * 100, 2),
      "%")

print("\nReport exported successfully!")

print("\nProject Completed Successfully!")