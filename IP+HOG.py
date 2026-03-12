import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from skimage.color import rgb2gray
from tqdm import tqdm

INPUT_DIR = "spectrograms"          
OUTPUT_DIR = "processed spectrograms"    
CSV_PATH = "hog_features_processed.csv"
TARGET_SIZE = (256, 256)    
SHARPEN = True              
CLAHE = True                
LOG_SCALE = False           

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def preprocess_image(img):
    gray = rgb2gray(img)
    gray = (gray * 255).astype(np.uint8)
    gray = cv2.resize(gray, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    if LOG_SCALE:
        gray = np.log1p(gray.astype(np.float32))
        gray = (255 * (gray - gray.min()) / (gray.max() - gray.min() + 1e-8)).astype(np.uint8)
    if CLAHE:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    if SHARPEN:
        blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
        gray = cv2.addWeighted(gray, 1.3, blur, -0.3, 0) 
    return gray

def extract_hog(img):
    features_fine = hog(img.astype("float32") / 255.0,
                        orientations=9,
                        pixels_per_cell=(8, 8),
                        cells_per_block=(2, 2),
                        block_norm="L2-Hys",
                        transform_sqrt=True,
                        feature_vector=True)

    features_coarse = hog(img.astype("float32") / 255.0,
                          orientations=9,
                          pixels_per_cell=(16, 16),
                          cells_per_block=(2, 2),
                          block_norm="L2-Hys",
                          transform_sqrt=True,
                          feature_vector=True)

    features = np.hstack([features_fine, features_coarse])
    return features


all_features = []
all_labels = []

for label_name, label in [("class_0", 0), ("class_1", 1)]:
    in_dir = os.path.join(INPUT_DIR, label_name)
    out_dir = os.path.join(OUTPUT_DIR, label_name)
    ensure_dir(out_dir)

    for filename in tqdm(os.listdir(in_dir), desc=f"Processing {label_name}"):
        in_path = os.path.join(in_dir, filename)
        out_path = os.path.join(out_dir, filename)
        img = cv2.imread(in_path)
        if img is None:
            continue
        proc = preprocess_image(img)
        cv2.imwrite(out_path, proc)
        feat = extract_hog(proc)

        all_features.append(feat)
        all_labels.append(label)

df = pd.DataFrame(all_features)
df["label"] = all_labels
df.to_csv(CSV_PATH, index=False)

print(f"✅ Done! Processed images saved to {OUTPUT_DIR}")
print(f"✅ HOG features saved to {CSV_PATH}")
