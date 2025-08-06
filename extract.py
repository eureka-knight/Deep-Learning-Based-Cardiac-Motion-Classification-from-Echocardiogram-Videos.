import pandas as pd
import os
from heart_classifier import extract_frames

meta = pd.read_csv('FileList.csv')  # contains mapping of file names and labels

for idx, row in meta.iterrows():
    vid = row['FileName'] + '.avi'
    ef = row['EF']  # ejection fraction
    class_folder = 'frames/normal' if ef >= 50 else 'frames/abnormal'
    extract_frames(f'videos/{vid}', class_folder)
    # Limit to first 20 videos to control size
    if idx >= 9:
        break
