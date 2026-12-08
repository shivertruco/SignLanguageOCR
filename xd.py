import os

DATA_DIR = './data'  # Ensure this path is correct

# Iterate through directories in DATA_DIR
for dir_ in os.listdir(DATA_DIR):
    dir_path = os.path.join(DATA_DIR, dir_)
    if os.path.isdir(dir_path):  # Ensure it's a directory
        for img_path in os.listdir(dir_path)[:1]:
            img_path_full = os.path.join(dir_path, img_path)
            # Process the image path
            print(img_path_full)