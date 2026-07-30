import ast
import pandas as pd

json_file = "dataset_angles.json"
csv_file = "data/YogaPose_Final_Dataset.csv"

with open(json_file, "r") as f:
    data = ast.literal_eval(f.read())

rows = []

for pose_name, angles in data.items():
    row = {
        "Label": pose_name
    }
    row.update(angles)
    rows.append(row)

df = pd.DataFrame(rows)

df.to_csv(csv_file, index=False)

print("CSV created successfully:")
print(csv_file)

print(df.head())