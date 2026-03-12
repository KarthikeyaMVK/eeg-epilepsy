import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

ROOT_DATA_DIR = r'C:\Users\wizar\OneDrive\Desktop\ResearchWork'
OUTPUT_DIR = "spectrograms"
FS = 173.61 

SET_LABELS = {
    'A': 0,
    'B': 0,
    'C': 0,
    'D': 0,
    'E': 1
}

def load_signal(file_path):
    with open(file_path, 'r') as f:
        data = [int(line.strip()) for line in f if line.strip()]
    return np.array(data)

def save_spectrogram(signal, output_path):
    f, t, Sxx = spectrogram(signal, fs=FS, nperseg=256, noverlap=128)
    Sxx_log = 10 * np.log10(Sxx + 1e-8)
    
    plt.figure(figsize=(5, 3))
    plt.pcolormesh(t, f, Sxx_log, shading='gouraud', cmap='inferno')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close()

for folder in SET_LABELS:
    folder_path = os.path.join(ROOT_DATA_DIR, folder)
    label = SET_LABELS[folder]
    output_folder = os.path.join(OUTPUT_DIR, f"class_{label}")
    os.makedirs(output_folder, exist_ok=True)

    for file_name in sorted(os.listdir(folder_path)):
        if file_name.endswith(".txt"):
            file_path = os.path.join(folder_path, file_name)
            signal = load_signal(file_path)
            output_file = os.path.join(output_folder, file_name.replace(".txt", ".png"))
            save_spectrogram(signal, output_file)
    print(f"Processed folder {folder} -> class {label}")
print("All spectrograms saved by class.")
