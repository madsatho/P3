import pandas as pd
from pathlib import Path
import os

names=['train', 'test', 'val']

def read(csv_file):
    root=f"../data/{csv_file}_labels.csv"
    file=pd.read_csv(root)
    df=pd.DataFrame(file)
    return df


def make_combined():
    train_df = read('new_train')
    test_df = read('new_test')
    val_df = read('new_val')

    comined_df = pd.concat([train_df, test_df, val_df]).reset_index(drop=True)

    comined_df.to_csv("../data/combined_labels.csv", index=False)


def sletning(label):

    spec = 'real' if label == 1 else 'fake'
    csv_file = f"duplicates_to_review_{spec}.csv"

    with open(csv_file, "r") as f:
        filenames = [line.strip() for line in f]

    directory = "../data/my_real_vs_ai_dataset/my_real_vs_ai_dataset"
    subfolder = "real" if label == 1 else "ai_images"
    count = 0

    for name in filenames:
        path = os.path.join(directory, subfolder, name)
        if os.path.exists(path):
            os.remove(path)
            count += 1
        else:
            print(f"Not found: {path}")
    print(f"Deleted {count} images")

def real_n_fake():
    df = pd.read_csv("../data/new_combined_labels.csv")
    df[df["label"] == 1].reset_index(drop=True).to_csv("../data/real_labels.csv", index=False)
    df[df["label"] == 0].reset_index(drop=True).to_csv("../data/fake_labels.csv", index=False)

def new_csv(label):
    directory = "../data/my_real_vs_ai_dataset/my_real_vs_ai_dataset"
    subfolder = "real" if label == 1 else "ai_images"
    path = os.path.join(directory, subfolder)

    images = pd.DataFrame({"filename": sorted(p.name for p in Path(path).iterdir())})
    info = pd.read_csv("../data/combined_labels.csv", index_col=0)

    spec = 'real' if label == 1 else 'fake'
    images.merge(info, on="filename", how="left").to_csv(f"../data/new_{spec}_labels.csv", index=False)

def new_split():
    df0 = pd.read_csv("../data/new_fake_labels.csv")
    df1 = pd.read_csv("../data/new_real_labels.csv")

    train, val, test = [], [], []

    for df in [df0, df1]:
        df = df.sample(frac=1, random_state=42)  # shuffle
        n = len(df)
        train.append(df.iloc[: int(0.7 * n)])
        val.append(df.iloc[int(0.7 * n): int(0.9 * n)])
        test.append(df.iloc[int(0.9 * n):])

    pd.concat(train).sample(frac=1, random_state=42).to_csv("../data/new_train_labels.csv", index=False)
    pd.concat(val).sample(frac=1, random_state=42).to_csv("../data/new_val_labels.csv", index=False)
    pd.concat(test).sample(frac=1, random_state=42).to_csv("../data/new_test_labels.csv", index=False)

df1=read('new_train')
df2=read('new_test')
df3=read('new_val')

df4=df3


df_false=df4[df4["label"] == 0]
df_true=df4[df4["label"] == 1]


print('Dette er for new_val')
print(f"False: {len(df_false)}")
print(f"True: {len(df_true)}")

