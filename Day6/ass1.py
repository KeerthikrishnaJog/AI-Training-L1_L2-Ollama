#give me a python code to take a CSV file input of marks consisting marks subject and name and then calculate the average and identify the top 3 students and return an output in the format of a new tabular format with the name, marks, and subject of the top 3 students.  Sure! Below is a Python code that takes a CSV file input containing students' names, marks, and subjects, calculates the average marks, identifies the top 3 students, and returns the output in a tabular format.```python

import pandas as pd

# Read the CSV file
df = pd.read_csv('marks.csv')

# Calculate the average marks
average_marks = df['marks'].mean()

# Identify the top 3 students
top_3_students = df.nlargest(3, 'marks')

# Display the results
print("Average Marks:", average_marks)
print("Top 3 Students:")
print(top_3_students[['name', 'marks', 'subject']])