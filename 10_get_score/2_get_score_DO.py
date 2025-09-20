import os
import json
import sys
from openai import OpenAI
from tqdm import tqdm
import argparse
from zhipuai import ZhipuAI

def compare_json_files(folder1, folder2):
    # Get all json files in the two folders
    files_folder1 = set(f for f in os.listdir(folder1) if f.endswith('.json'))
    files_folder2 = set(f for f in os.listdir(folder2) if f.endswith('.json'))

    # Check if there are json files with the same name
    common_files = files_folder1.intersection(files_folder2)
    
    if not common_files:
        print("No json files with the same name found")
        return

    all_qa_same = True  # Used to track whether all QA pairs are the same

    # Iterate through all common files and add a progress bar
    for file_name in tqdm(common_files, desc="Comparing JSON files", unit="file"):
        file_path_1 = os.path.join(folder1, file_name)
        file_path_2 = os.path.join(folder2, file_name)

        try:
            # Open and load file content
            with open(file_path_1, 'r', encoding='utf-8') as f1, open(file_path_2, 'r', encoding='utf-8') as f2:
                data1 = json.load(f1)
                data2 = json.load(f2)

            # Compare the data in the files
            if not compare_data(data1, data2):
                print(f"File {file_name} content is different")
                all_qa_same = False  # If any file is different, set the flag to False

        except Exception as e:
            print(f"Error processing file {file_name}: {e}")

    # If all QA pairs in all files are the same, output a prompt
    if all_qa_same:
        return True
    else:
        return False

def compare_data(data1, data2):
    # Determine if the data in the two files is exactly the same
    if len(data1) != len(data2):
        return False

    # Assuming the structure of the two files is the same, compare the values of each key
    for key in data1:
        if key not in data2:
            return False
        list1 = data1[key]
        list2 = data2[key]
        
        if len(list1) != len(list2):
            return False

        for qa1, qa2 in zip(list1, list2):
            # Compare the Q in each QA dictionary to see if they are the same
            if qa1.get('Q') != qa2.get('Q'):
                return False
    return True

def process_json_files(folder1, folder2, api_key,output_folder):
    # Get all json files in the two folders
    files_folder1 = [f for f in os.listdir(folder1) if f.endswith('.json')]
    files_folder2 = [f for f in os.listdir(folder2) if f.endswith('.json')]

    # If the output folder does not exist, create it
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Iterate through each file in folder1
    for file_name in tqdm(files_folder1, desc="Processing files", unit="file"):
        file_path_1 = os.path.join(folder1, file_name)
        file_path_2 = os.path.join(folder2, file_name)
        output_file_path = os.path.join(output_folder, file_name)

        # If the output file already exists, skip this file
        if os.path.exists(output_file_path):
            print(f"File {file_name} has already been processed, skipping...")
            continue

        if file_name in files_folder2:  # Only process if the file also exists in folder2
            try:
                # Open and load file content
                with open(file_path_1, 'r', encoding='utf-8') as f1, open(file_path_2, 'r', encoding='utf-8') as f2:
                    data1 = json.load(f1)
                    data2 = json.load(f2)

                # Process the QA data in the files and insert scores
                process_data(data1, data2, api_key)

                # Save the modified data to a new file
                output_file_path = os.path.join(output_folder, file_name)
                with open(output_file_path, 'w', encoding='utf-8') as output_file:
                    json.dump(data1, output_file, ensure_ascii=False, indent=4)

            except Exception as e:
                print(f"Error processing file {file_name}: {e}")

def process_data(data1, data2, api_key):
    # Assuming each file has multiple keys, each key corresponds to a list of QA pairs
    for key in data1:
        list1 = data1[key]
        list2 = data2[key]
        
        for qa1, qa2 in zip(list1, list2):
            if 'Q' not in qa1 or 'A' not in qa1 or 'A' not in qa2:
                sys.exit(0)
                raise ValueError(f"Missing Q or A field: {qa1}, {qa2}")

            # Get question, answer, and pred
            question = qa1['Q']
            answer = qa1['A']
            pred = qa2['A']

            # Get the score
            score = get_score(question, answer, pred, api_key)

            # Insert the score into the A field of qa1
            if score>=0 and score<=5:
                qa1['A'] = score
            else:
                print(score)
                sys.exit(0)


# Example get_score function
def get_score(question, answer, pred, api_key, max_retries=3):
    """
    Evaluates the factual accuracy of the prediction using GPT-3.
    Returns a factual accuracy score.
    """
    client = ZhipuAI(api_key=api_key)
    
    for _ in range(max_retries):
        try:
            # Call OpenAI API to get the factual accuracy score
            response = client.chat.completions.create(
                model="glm-4-flash",
                messages=[
                    {
                        "role": "system",
                        "content":
                            "You are an AI assistant tasked with evaluating the detail orientation of generative outputs for video-based question-answer pairs. "
                            "Your task is to compare the predicted answer with the correct answer and determine its level of detail, considering both completeness and specificity."
                            "------"
                            "##INSTRUCTIONS: "
                            "- Check if the predicted answer covers all major points from the video. The response should not leave out any key aspects.\n"
                            "- Evaluate whether the predicted answer includes specific details rather than just generic points. It should provide comprehensive information that is tied to specific elements of the video.\n"
                            "- Consider synonyms or paraphrases as valid matches.\n"
                            "- Do not assume anything from the world knowledge."
                            "- Provide a single evaluation score that reflects the level of detail orientation of the prediction, considering both completeness and specificity.\n"
                            "- Assign a detail orientation score between 0 and 5, where 5 indicates the highest level of detail orientation.\n"
                            "- Base your evaluation on the following scale:\n"
                            "  5: PERFECT match in terms of completeness and specificity with no errors.\n"
                            "  4: Very little omissions or lack of specific details, but mostly complete.\n"
                            "  3: Most of the specific details are correct with minor unnoticeable omissions or discrepancies.\n"
                            "  2: Very little correct details, though some details are correct.\n"
                            "  1: Mostly incorrect details.\n"
                            "  0: COMPLETELY incorrect and incomplete response with generic points only."
                    },
                    {
                        "role": "user",
                        "content":
                            "Please evaluate the following video-based question-answer pair:\n\n"
                            f"Question: {question}\n"
                            f"Correct Answer: {answer}\n"
                            f"Predicted Answer: {pred}\n\n"
                            "Provide your evaluation only as a factual accuracy score where the factual accuracy score is an integer value between 0 and 5, with 5 indicating the highest level of factual consistency. "
                            "Provide your evaluation only as a factual accuracy score, an integer between 0 and 5, and ONLY the number. "
                            "Do not include any explanations, text, or JSON format. Just return the integer value as a plain number."
                    }
                ],
                temperature=0.0
            )
            # response_message = response.choices[0].message.content
            answer = response.choices[0].message
            content = dict(answer)["content"]
            content_no_newlines = content.replace("\n", "")  # Replace newline characters
            score = int(content_no_newlines.strip())  # Convert the response to an integer
            
            return score
        
        except Exception as e:
            print(f"Error during API call: {e}")
            continue
    return -1  # If all retries fail, return -1 as a fallback

# Define command line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Process JSON files and compare data.")
    parser.add_argument('correct_folder', type=str, help="Path to json file folder")
    parser.add_argument('pred_folder', type=str, help="Path