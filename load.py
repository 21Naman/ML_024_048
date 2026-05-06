from datasets import load_dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from collections import Counter

dataset    = load_dataset("dair-ai/emotion")
label_names = dataset['train'].features['label'].names

full_df = pd.concat([pd.DataFrame(dataset[s]) for s in ['train','validation','test']], ignore_index=True)
df, _   = train_test_split(full_df, train_size=8000, random_state=42, stratify=full_df['label'])
df      = df.reset_index(drop=True)

X, y = df['text'].tolist(), df['label'].tolist()

X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.1,  random_state=42, stratify=y)
X_train,    X_val,  y_train,    y_val  = train_test_split(X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

