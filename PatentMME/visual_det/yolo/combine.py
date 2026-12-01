import json

file_a = "final_full_train_yolo.json"
file_b = "final_val.json"
file_c = "final_full_yolo_infer.json"   # New file

# Load A
with open(file_a, "r", encoding="utf-8") as f:
    data_a = json.load(f)

# Load B
with open(file_b, "r", encoding="utf-8") as f:
    data_b = json.load(f)

data_c = {**data_b, **data_a}

# Save into a new file
with open(file_c, "w", encoding="utf-8") as f:
    json.dump(data_c, f, indent=4, ensure_ascii=False)

print(f"Successfully combined both files into {file_c}")