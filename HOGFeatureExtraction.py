import os
import numpy as np
import pandas as pd
from skimage.io import imread
from skimage.color import rgb2gray, rgba2rgb
from skimage.transform import resize
from skimage.feature import hog

base_dir = 'spectrograms'

image_size = (64, 64)

hog_features = []
labels = []

for class_folder in os.listdir(base_dir):
    class_path = os.path.join(base_dir, class_folder)
    if not os.path.isdir(class_path):
        continue
    label = int(class_folder.split('_')[-1])
    for img_file in os.listdir(class_path):
        if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(class_path, img_file)
            img = imread(img_path)
            if img.shape[-1] == 4:
                img = rgba2rgb(img)
            gray_img = rgb2gray(img)
            resized_img = resize(gray_img, image_size)

            features = hog(resized_img,
                           orientations=9,
                           pixels_per_cell=(4, 4),
                           cells_per_block=(2, 2),
                           block_norm='L2-Hys',
                           visualize=False)

            hog_features.append(features)
            labels.append(label)

X = np.array(hog_features)
y = np.array(labels)

print("Shape of feature matrix X:", X.shape)
print("Shape of label array y:", y.shape)

data = np.hstack((X, y.reshape(-1, 1)))
num_features = X.shape[1]
columns = [f'f{i}' for i in range(num_features)] + ['label']
df = pd.DataFrame(data, columns=columns)
df.to_csv('hog_features.csv', index=False)
print("CSV file 'hog_features.csv' has been created successfully.")