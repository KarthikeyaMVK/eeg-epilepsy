import os
import pandas as pd
DATASET_PATH = r'C:\Users\wizar\OneDrive\Desktop\ResearchWork'
SET_LABELS = {
    'A': 0,
    'B': 0,
    'C': 0,
    'D': 0,
    'E': 1,
}
def collect_eeg_file_paths(dataset_root, set_labels):
    data_records = []
    for folder, label in set_labels.items():
        folder_path = os.path.join(dataset_root, folder)
        if not os.path.isdir(folder_path):
            print(f"Skipping {folder_path} (not found)")
            continue
        for filename in sorted(os.listdir(folder_path)):
            if filename.endswith(".txt"):
                full_path = os.path.join(folder_path, filename)
                data_records.append({
                    'filepath': full_path,
                    'filename': filename,
                    'set': folder,
                    'label': label
                })
    return pd.DataFrame(data_records)
df = collect_eeg_file_paths(DATASET_PATH, SET_LABELS)
df.to_csv("bonn_eeg_file_labels.csv", index=False)
print("Combined dataset saved to 'bonn_eeg_file_labels.csv'")