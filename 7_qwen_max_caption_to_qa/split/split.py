import json
import os
import random
import shutil

# Assume the path of the data.json file
data_json_path = 'UCF_qwen_category.json'
# Assume the path of the QA_json folder
qa_json_folder = 'UCF_QA'
# Target folder paths
train_folder = 'train'
test_folder = 'test'

# Read the data.json file
with open(data_json_path, 'r') as f:
    data = json.load(f)

# List to store filenames that do not meet the criteria
invalid_files = []

# Lists to store normal and abnormal video filenames
normal_files = []
abnormal_files = []

count_normal = 0
count_abnormal = 0
count_all = 0

# Iterate through all entries in data.json
for key, value in data.items():
    category_list = value['category']

    for idx, category in enumerate(category_list, start=1):  # Start from 1, as indexing starts from 1
        # Generate QA filename using key and index
        qa_json_filename = f"{qa_json_folder}/{key}_{idx}.json"  # Use key and category index as filename

        count_all += 1

        # Check if the QA file exists
        if os.path.exists(qa_json_filename):
            with open(qa_json_filename, 'r') as qa_file:
                qa_data = json.load(qa_file)

                # Set the expected qa_count based on category
                if category == "normal":
                    expected_qa_count = 18
                    normal_files.append(qa_json_filename)  # Add to normal files list
                    count_normal += 1
                else:
                    expected_qa_count = 6
                    abnormal_files.append(qa_json_filename)  # Add to abnormal files list
                    count_abnormal += 1

                # Calculate the actual number of QA data dictionary pairs
                qa_count = sum(len(v) for v in qa_data.values())  # Assuming QA data is stored in dictionary form

                # If qa_count does not match the expected value, record the file that does not meet the criteria
                if qa_count != expected_qa_count:
                    invalid_files.append(qa_json_filename)
        else:
            print(f"QA file {qa_json_filename} does not exist.")

# Output filenames that do not meet the criteria
if invalid_files:
    print("The following QA files do not meet the expected QA count:")
    for invalid_file in invalid_files:
        print(invalid_file)
else:
    print("All QA files meet the expected QA count.")

print(f"Total number of segments in the UCF dataset: {count_all}")
print(f"Number of normal segments in the UCF dataset: {count_normal}")
print(f"Number of abnormal segments in the UCF dataset: {count_abnormal}")

# Shuffle the file lists
random.shuffle(normal_files)
random.shuffle(abnormal_files)

# Split into training and testing sets with an 8:2 ratio
normal_train = normal_files[:int(0.8 * len(normal_files))]
normal_test = normal_files[int(0.8 * len(normal_files)):]
abnormal_train = abnormal_files[:int(0.8 * len(abnormal_files))]
abnormal_test = abnormal_files[int(0.8 * len(abnormal_files)):]

# Output the split results
print(f"Number of normal videos in the training set: {len(normal_train)}")
print(f"Number of normal videos in the testing set: {len(normal_test)}")
print(f"Number of abnormal videos in the training set: {len(abnormal_train)}")
print(f"Number of abnormal videos in the testing set: {len(abnormal_test)}")

# Create target folders
folders = [train_folder, test_folder, os.path.join(train_folder, 'UCF_normal'), os.path.join(test_folder, 'UCF_normal'),
           os.path.join(train_folder, 'UCF_abnormal'), os.path.join(test_folder, 'UCF_abnormal')]

for folder in folders:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Define a function to move files to the corresponding folder
def move_files(file_list, target_folder):
    for file in file_list:
        shutil.copy(file, target_folder)

# Move files to the corresponding folders
move_files(normal_train, os.path.join(train_folder, 'UCF_normal'))
move_files(normal_test, os.path.join(test_folder, 'UCF_normal'))
move_files(abnormal_train, os.path.join(train_folder, 'UCF_abnormal'))
move_files(abnormal_test, os.path.join(test_folder, 'UCF_abnormal'))