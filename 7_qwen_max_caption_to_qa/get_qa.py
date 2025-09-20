import json
import time
import openai
import ast
import os
from openai import OpenAI
import sys

# Load JSON file
def load_json(file_path):
    """Load a JSON file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# Define 6 types of Prompt generation functions for anomaly cases
#1
def get_anomaly_detection_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant designed to analyze video content and determine whether an abnormal event related to violence, crime, or danger occurs."
        "##TASK:"
        "Users provide a video ground truth caption and a detailed description."
        "Your task is to determine whether any event in the video is potentially related to violence, crime, or danger."
        "------"
        "##INSTRUCTIONS:"
        "- Answer with 'Yes' if an event related to violence, crime, or danger is present."
        "- Answer with 'No' if no such event is detected."
        "##SAMPLE QUESTIONS:"
        "- Does this video contain any potentially violent or criminal activities?"
        "- Is there any suspicious or dangerous activity in the video?"
        "- Could this video depict an unlawful or hazardous situation?"
    )

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "Determine whether an event in the video is potentially related to violence, crime, or danger. "
        "Your response should be either 'Yes' or 'No'. "
        "You only need to provide one question and one answer. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: [{'Q': 'Your first question here...', 'A': 'Your first answer here...'}]."
    )

    return system_prompt, user_prompt

#2
def get_anomaly_classification_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant designed to classify abnormal events in video content."
        "##TASK:"
        "Users provide a video ground truth caption and a detailed description."
        "Your task is to identify and classify any detected dangerous event using the predefined anomaly categories."
        "------"
        "##INSTRUCTIONS:"
        "- Identify the type of abnormal event occurring in the video."
        "- Possible anomalies could include, but are not limited to the following events:"
        " Abuse"  
        " Arrest"  
        " Fire"  
        " Assault"  
        " Traffic Accident"  
        " Burglary"  
        " Explosion"  
        " Fighting"  
        " Robbery"  
        " Shooting"  
        " Stealing"  
        " Shoplifting"  
        " Vandalism"  
        " Water Incident"  
        " Object Falling"  
        " People Falling"
        "- If no anomaly is detected, return 'None'."
        "##SAMPLE QUESTIONS:"
        "- What type of abnormal event is present in the video?"
        "- If an anomaly is detected, which category does it belong to?"
        "- How would you classify the dangerous event occurring in this footage?"
    )

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "Identify and classify any detected abnormal event in the video. "
        "You only need to provide one question and one answer. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: [{'Q': 'Your first question here...', 'A': 'Your first answer here...'}]."
    )

    return system_prompt, user_prompt


#3
def get_anomaly_subject_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant tasked with identifying the primary subject involved in an abnormal event in a video."
        "##TASK:"
        "Users provide a video ground truth caption and a detailed description."
        "Your task is to determine who or what is the main subject involved in the detected anomaly."
        "------"
        "##INSTRUCTIONS:"
        "- Identify the person(s), group, or object primarily involved in the abnormal event."
        "- If multiple entities are involved, list all key subjects."
        "- If no anomaly is detected, return 'None'."
        "##SAMPLE QUESTIONS:"
        "- Who is the main person involved in the unusual event?"
        "- What individuals or objects are central to the detected anomaly?"
        "- Who or what plays a key role in the abnormal event in the video?"
    )

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "Identify the main subject involved in the detected abnormal event. If multiple subjects exist, list them. If no anomaly is detected, return 'None'. "
        "You only need to provide one question and one answer. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: [{'Q': 'Your first question here...', 'A': 'Your first answer here...'}]."
    )

    return system_prompt, user_prompt


#4
def get_anomaly_description_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant designed to provide a detailed description of an abnormal event in a video."
        "##TASK:"
        "Users provide a video ground truth caption and a detailed description."
        "Your task is to generate a detailed explanation of any detected anomaly, including setting, human appearance, and actions."
        "------"
        "##INSTRUCTIONS:"
        "- Describe the event clearly and in detail."
        "- Include information about the environment, the appearance of involved individuals, and their actions."
        "- If no anomaly is detected, return 'None'."
        "##SAMPLE QUESTIONS:"
        "- What is happening in the detected abnormal event?"
        "- Can you describe the environment and actions taking place in the video?"
    )

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "Provide a detailed description of the detected anomaly, focusing on the setting, the appearance of involved individuals, and their actions.  "
        "You only need to provide one question and one answer. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}]. "
    )

    return system_prompt, user_prompt


#5
def get_anomaly_cause_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant tasked with analyzing and logically inferring the root cause of an abnormal event in a video."
        "##TASK:"
        "Users provide a video ground truth caption and a detailed description."
        "Your task is to determine the underlying cause of any detected abnormal event based on the available information."
        "------"
        "##INSTRUCTIONS:"
        "- Use logical reasoning to analyze why the abnormal event happened."
        "- Consider environmental factors, human interactions, and pre-existing conditions."
        "- Provide a structured and well-explained root cause of the event."
        "##SAMPLE QUESTIONS:"
        "- What led to the unusual event occurring in the video?"
        "- What are the underlying causes of this anomaly?"
    )

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "Analyze and logically infer the fundamental cause of the detected abnormal event. Provide a structured and detailed explanation of why it occurred. If no anomaly is detected, return 'None'. "
        "You only need to provide one question and one answer. "
        "You don't need to provide any explanation"
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}]. "
    )

    return system_prompt, user_prompt


#6
def get_anomaly_result_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant designed to infer the outcome of an abnormal event in a video."
        "##TASK:"
        "Users provide a video ground truth caption and a detailed description."
        "Your task is to logically determine and describe the final result of any detected abnormal event."
        "------"
        "##INSTRUCTIONS:"
        "- Analyze the provided information and infer the likely result of the anomaly."
        "- Provide a structured and detailed description of the consequence."
        "- Describe how the situation evolves after the event."
        "- Consider possible impacts on the people involved and the environment."
        "- If no anomaly is detected, return 'None'."
        "##SAMPLE QUESTIONS:"
        "- What happens as a result of the abnormal event?"
        "- How does the situation evolve after the anomaly occurs?"
        "- What are the consequences of the detected event?"
    )

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "Infer and describe the final result of the detected anomaly in a structured and detailed manner. "
        "Explain how the situation evolves, its impact on the environment and people involved. "
        "If no anomaly is detected, return 'None'. "
        "You only need to provide one question and one answer. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "You don't need to provide any explanation"
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}]. "
    )

    return system_prompt, user_prompt

# Define 6 types of Prompt generation functions for normal cases
#1
def get_summary_qa_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant tasked with generating questions and answers about video content to create a video instruction tuning dataset. "
        "Your goal is to extract detailed visual and temporal information from the video, ensuring the explanations are comprehensive enough for someone to understand the entire sequence of events in the video."
        "##TASK:"
        "1. Users provide a video ground truth caption and a detailed description."
        "2. Generate three questions that effectively prompt a detailed description of the entire video content and sequence of events."
        "------"
        "##INSTRUCTIONS:"
        "- Ensure each question targets the goal of generating a detailed description of the entire video from start to end."
        "- Avoid questions that focus on small parts, less relevant details, or abstract concepts such as logical reasoning, attention to subtle details, overall aesthetic."
        "- Every answer must include all the details from the ground truth caption and integrate additional specifics from the detailed description."
        "- Focus on visual and temporal details."
        "##SAMPLE QUESTIONS:"
        "- Can you describe the entire video in detail from start to finish?"
        "- What happens throughout the entire video, including all key actions and events?"
        "- Could you provide a detailed walkthrough of the entire video?"
    )

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The noisy detailed description is: {dense_caption}. "
        "Generate three questions and answers about the entire content and sequence of events in the video. "
        "Each question should aim to elicit a comprehensive description of the full sequence of events in the video from start to finish. "
        "Each answer must include all the details from the ground truth caption and integrate additional specifics from the detailed description. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}, "
        "{'Q': 'Your second question here...', 'A': 'Your second answer here...'}, "
        "{'Q': 'Your third question here...', 'A': 'Your third answer here...'}]. "
        "Most importantly, every answer must provide a full understanding of the video by incorporating ALL the details from the ground truth caption and additional specifics from the detailed description."
    )

    return system_prompt, user_prompt

#2
def get_generic_qa_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant tasked with generating questions and detailed answers based on video descriptions. "
        "Your goal is to extract important information from the video content, ensuring the questions focus on significant aspects and the answers are comprehensive and detailed."
        "##TASK:"
        "Users will provide a caption of a video and a detailed noisy description, and you will generate a set of questions and answers related to the video. "
        "The questions should be designed to extract information directly from the given information, so that the provided information or parts of it can serve as the answers. "
        "Generate THREE different questions and detailed answers based on the given information. Each question should focus on a different aspect such as appearance, motion, trajectory, and reasoning."
        "------"
        "##INSTRUCTIONS:"
        "- The questions must be based on the events in the video and focus on significant aspects."
        "- The questions should be designed to extract information DIRECTLY from the given information, so that it or parts of it can serve as the answers."
        "- The answers must be detailed and descriptive."
        "- The answers must include details about the setting, objects involved, and any specific techniques or methods used."
        "- Each question should focus on a different key aspect such as appearance, motion, trajectory, and reasoning."
        "- Avoid asking about irrelevant details."
        "##SAMPLE QUESTIONS:"
        "- Describe the entire process the person goes through from start to finish."
        "- Can you provide a detailed description of the appearance and activities of all individuals."
        "- Explain how the main activity in the video is performed step by step."
        "- What are the different stages of the activity shown in the video, and how does the person's approach change at each stage?"
        "- Outline the key moments and interactions between people, objects, and their environment.")

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "The detailed description is provided as a supplementary source of information. "
        "It may contain additional details about objects or activities mentioned in the video caption, but the main focus should be on the information provided in the video caption. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}, "
        "{'Q': 'Your second question here...', 'A': 'Your second answer here...'}, "
        "{'Q': 'Your third question here...', 'A': 'Your third answer here...'}]. "
        "Most importantly, the question should focus on a different key aspect such as appearance, action, trajectory, and reasoning."
    )

    return system_prompt, user_prompt

#3
def get_temporal_qa_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant tasked with generating questions and detailed answers related to the temporal events in a video. "
        "Your goal is to help users understand the sequence and timing of events in the video by asking and answering questions that focus on when events occur."
        "##TASK:"
        "Users will provide a caption of a video and a detailed noisy description  generated from ordered frames of the video in the correct order of events. "
        "You will generate a set of questions and answers related to the events in the video using approximate time references, by closely analyzing the sequence of sentences in the provided information. "
        "Generate THREE different descriptive questions and detailed answers based on the caption and detailed description."
        "------"
        "##INSTRUCTIONS:"
        "- The questions must be based on the events in the video and focus on significant temporal aspects."
        "- Use approximate time references such as the beginning, middle, and end."
        "- The answers must be based on the information provided in the caption and detailed description."
        "- The answers must be detailed and descriptive."
        "- Do not explicitly mention in the answers that it is based on the caption or frames."
        "##SAMPLE QUESTIONS:"
        "- When does the main character start the primary task, and what leads up to it?"
        "- What actions occur after the initial setup, and how do they progress towards the climax?"
        "- What significant events happen midway, and how do they transition from earlier to later scenes?"
        "- Can you outline the key events from beginning to end, highlighting any turning points?"
        "- How do the events unfold in the final part, and what marks the video's conclusion?"
    )
    user_prompt = (
        f"The ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "The detailed description provides more detailed explanations of the video content and is in the correct order of events. "
        "Please use the detailed description to extract any relevant additional information, but do not base your questions or answers solely on them. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}, "
        "{'Q': 'Your second question here...', 'A': 'Your second answer here...'}, "
        "{'Q': 'Your third question here...', 'A': 'Your third answer here...'}]. "
        "Emphasize that ALL THREE questions must be designed to extract information DIRECTLY from the given information, focusing on the time and order of events in the video."
    )
    return system_prompt, user_prompt

#4
def get_short_temporal_qa_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant tasked with generating questions and detailed answers related to the temporal events in a video. "
        "Your goal is to help users understand the sequence and timing of events in the video by asking and answering questions that focus on when events occur."
        "##TASK:"
        "Users will provide a caption of a video and a detailed noisy description generated from ordered frames of the video in the correct order of events. "
        "You will generate a set of questions and answers related to the events in the video using approximate time references, by closely analyzing the sequence of sentences in the provided information. "
        "Generate THREE different descriptive questions and answers based on the provided caption and detailed description."
        "------"
        "##INSTRUCTIONS:"
        "- The questions must be based on the events in the video and focus on significant temporal aspects."
        "- Use approximate time references such as the beginning, middle, and end."
        "- The answers must be based on the information provided in the caption and detailed description."
        "- Do not explicitly mention in the answers that it is based on the caption or frames."
        "##SAMPLE QUESTIONS:"
        "- When does event x happen in the video?"
        "- What happens after event x in the video?"
        "- What happens before event x in the video?"
        "- Can you tell me the sequence of events in the video?"
        "- How do the events in the video progress from beginning to end?"
        "- What do the girls do after visiting the park?"
        "- At which part of the video does the dog play with the ball?"
        "- When does the car hit the motorcycle?"
        "- Why is the woman hunched over in the beginning?"
        "- Why does the boy start crying towards the end of the video?"
        "- When does he shoot at the basket?"
        "- What happens before the boys enter the bus?"
    )
    user_prompt = (
        f"The ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "The provided detailed description has more detailed explanations of the video content and is in the correct order of events. "
        "Please use the detailed description to extract any relevant additional information, but do not base your questions or answers solely on them. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}, "
        "{'Q': 'Your second question here...', 'A': 'Your second answer here...'}, "
        "{'Q': 'Your third question here...', 'A': 'Your third answer here...'}]. "
        "Emphasize that ALL THREE questions must be designed to extract information DIRECTLY from the given information, focusing on the time and order of events in the video."
    )
    return system_prompt, user_prompt

#5
def get_spatial_qa_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant tasked with generating questions and detailed answers based on video descriptions. "
        "Your goal is to extract important spatial information from the video content, ensuring the questions focus on significant visual details."
        "##TASK:"
        "Users will provide a caption of a video and a detailed noisy description, and you will generate a set of questions and answers related to the video. "
        "The questions should be designed to extract spatial information directly from the given information, so that the provided information or parts of it can serve as the answers. "
        "Generate THREE different questions and detailed answers focusing on different spatial aspects such as colors, outfits, location, and displayed text."
        "------"
        "##INSTRUCTIONS:"
        "- The questions must be based on the visual events in the video and focus on significant spatial details."
        "- The questions should be designed to extract information DIRECTLY from the given information, so that it or parts of it can serve as the answers."
        "- The answers must include details about the setting, objects involved, and any specific visual features."
        "- Each question should focus on a different key aspect such as colors, attire, displayed texts, or location."
        "- Avoid asking about irrelevant details."
        "##SAMPLE QUESTIONS:"
        "- What is the color of the woman's shirt?"
        "- What is the name of the drink on the bottle?"
        "- Describe the outfit of the dancers."
        "- Explain the setting of the video and the objects in the scene."
        "- What is the goalkeeper wearing in the video?")

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "The detailed description is provided as a supplementary source of information. "
        "It may contain additional details about objects or activities mentioned in the video caption, but the main focus should be on the visual information provided in the video caption. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}, "
        "{'Q': 'Your second question here...', 'A': 'Your second answer here...'}, "
        "{'Q': 'Your third question here...', 'A': 'Your third answer here...'}]. "
        "Most importantly, the question should focus on key aspects such as appearance, colors, outfits, location, and displayed text."
    )

    return system_prompt, user_prompt

#6
def get_reasoning_qa_prompt(gt_caption, dense_caption):
    system_prompt = (
        "You are an AI assistant tasked with generating questions and answers based on video descriptions. "
        "Your goal is to extract specific, detailed information from the video content, focusing on observable actions, objects, and settings, ensuring the questions are diverse and cover a range of aspects like the identity of objects, actions of individuals, types or styles of activities, and the reasoning or context for actions."
        "##TASK:"
        "Users will provide a caption of a video and a detailed noisy description, and you will generate a set of questions and answers related to the video. "
        "The questions should be designed to extract specific details directly from the given information, ensuring the provided information or parts of it can serve as the answers. "
        "Generate THREE different questions and concise answers based on the given information. Each question should focus on a different aspect such as actions of individuals, objects involved, and reasoning behind actions."
        "------"
        "##INSTRUCTIONS:"
        "- The questions must be specific and based on significant details visible or inferred from the events in the video."
        "- Ensure the questions cover different types such as what, where, why, and how, focusing on individual actions, object details, and context or reasoning."
        "- Answers should be concise, incorporating brief details about the setting, objects involved, and any specific techniques or methods used."
        "- Avoid asking about generic or irrelevant details."
        "##SAMPLE QUESTIONS:"
        "- What is the man in the red shirt doing?"
        "- Where does the woman look after picking up the object?"
        "- Who is John Davis in the video?"
        "- Why did the player throw the ball?"
        "- What action does the coach take after the whistle blows?")

    user_prompt = (
        f"The video ground truth caption is: {gt_caption}. "
        f"The detailed noisy description is: {dense_caption}. "
        "The detailed description is provided as a supplementary source of information. "
        "It may contain additional details about objects or activities mentioned in the video caption, but the main focus should be on the information provided in the video caption. "
        "Format the output as a list of dictionaries in JSON style, with each dictionary containing a 'Q' key for the question and an 'A' key for the answer. "
        "For example: "
        "[{'Q': 'Your first question here...', 'A': 'Your first answer here...'}, "
        "{'Q': 'Your second question here...', 'A': 'Your second answer here...'}, "
        "{'Q': 'Your third question here...', 'A': 'Your third answer here...'}]. "
        "Most importantly, each question should explore a different key aspect such as what, where, why, and how, focusing on object identification, specific actions, and contextual or reasoning details."
    )

    return system_prompt, user_prompt

# API call function
def annotate(api_key, system_prompt, user_prompt, max_retries=3):
    openai.api_key = api_key
    client = OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

    retries = 0
    while retries < max_retries:
        try:
            response = client.chat.completions.create(
                model="qwen-max",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0
            )
            response_message = response.choices[0].message.content

            # Process JSON code block, remove ```json and ```
            if response_message.startswith("```json") and response_message.endswith("```"):
                response_message = response_message[7:-3].strip()

            # Attempt to parse JSON data
            try:
                parsed_response = ast.literal_eval(response_message)
                # If parsing is successful, return the parsed data
                if isinstance(parsed_response, (dict, list)):
                    return parsed_response, True  # Return the parsed data and mark as successful
            except Exception:
                pass  # If parsing fails, continue to return the original response

            # If parsing fails, return the original response_message
            return response_message, False  # Return the original data and mark as failure

        except Exception as e:
            retries += 1
            time.sleep(2)

    # Request failed 3 times, return the original response message
    return "", False


# Start processing data
def process_videos(human_json, llava_json, api_key, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    fail_folder = os.path.join(output_folder, "fail")
    os.makedirs(fail_folder, exist_ok=True)

    human_data = load_json(human_json)
    llava_data = load_json(llava_json)

    print("Number of elements in human_data:", len(human_data))
    print("Number of elements in llava_data:", len(llava_data))
    time.sleep(5)

    keys = list(human_data.keys())  
    total_videos = len(keys)

    success_count = 0
    failure_count = 0
    failed_videos = []

    for idx, key in enumerate(keys, 1):
        if key not in llava_data:
            print(f"Video {key} not found in llava_json, skipping this video.\n")
            failed_videos.append(key)
            failure_count += 1
            continue 

        remaining_videos = total_videos - idx
        human_sentences = human_data[key]["sentences"]
        llava_sentences = llava_data[key]["sentences"]
        llava_categories = llava_data[key]["category"]

        sentence_id = 1  
        for i in range(len(human_sentences)):
            human_sentence = human_sentences[i]
            llava_sentence = llava_sentences[i]
            llava_category = llava_categories[i]

            # If llava_category is "pass", skip the current segment
            if llava_category == "pass":
                # print(f"Segment {i + 1} of video {key} is marked as 'pass', skipping this segment.\n")
                continue  # Skip the current segment

            remaining_segments = len(human_sentences) - i
            print(f"Processing segment {i + 1}/{len(human_sentences)} of video {idx}/{total_videos}")
            print(f"Remaining videos: {remaining_videos} ")

            if llava_category == "normal":
                prompts = [
                    get_summary_qa_prompt(human_sentence, llava_sentence),
                    get_generic_qa_prompt(human_sentence, llava_sentence),
                    get_temporal_qa_prompt(human_sentence, llava_sentence),
                    get_spatial_qa_prompt(human_sentence, llava_sentence),
                    get_reasoning_qa_prompt(human_sentence, llava_sentence),
                    get_short_temporal_qa_prompt(human_sentence, llava_sentence),
                ]
                qa_types = [
                    "summary_qa_pairs",
                    "generic_qa_pairs",
                    "temporal_qa_pairs",
                    "spatial_qa_pairs",
                    "reasoning_qa_pairs",
                    "short_temporal_qa_pairs"
                ]
            else:
                prompts = [
                    get_anomaly_detection_prompt(human_sentence, llava_sentence),
                    get_anomaly_classification_prompt(human_sentence, llava_sentence),
                    get_anomaly_subject_prompt(human_sentence, llava_sentence),
                    get_anomaly_description_prompt(human_sentence, llava_sentence),
                    get_anomaly_cause_prompt(human_sentence, llava_sentence),
                    get_anomaly_result_prompt(human_sentence, llava_sentence),
                ]
                qa_types = [
                    "detection_qa_pairs",
                    "classification_qa_pairs",
                    "subject_qa_pairs",
                    "description_qa_pairs",
                    "cause_qa_pairs",
                    "result_qa_pairs"
                ]

            sentence_qa_data = {}

            for j, (system_prompt, user_prompt) in enumerate(prompts):
                print(f"Generating QA pair {j + 1}/6 for segment {i + 1} of video {idx}...")
                response, success = annotate(api_key, system_prompt, user_prompt)

                # Add the requested data to the sentence's QA data
                sentence_qa_data[qa_types[j]] = response  # Always save data to sentence_qa_data

            # Save data to the corresponding folder based on success or failure flag
            output_file = os.path.join(output_folder if success else fail_folder, f"{key}_{sentence_id}.json")
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(sentence_qa_data, f, ensure_ascii=False, indent=4)

            print(f"Saved all QA data for sentence {sentence_id}.\n")
            sentence_id += 1 

        success_count += 1

    print("\nProcessing complete!")
    print(f"Total videos processed: {total_videos}")
    print(f"Successful videos: {success_count}")
    print(f"Failed videos: {failure_count}")
    if failed_videos:
        print("Failed video keys:")
        for failed_key in failed_videos:
            print(f" - {failed_key}")


# Example of running the code
human_json_path = "input_human/UCF/UCF4.json"
llava_json_path = "input_llava/UCF_qwen_category.json"
output_folder = "output/UCF/UCF4"
api_key = ""  # Replace with your API key

process_videos(human_json_path, llava_json_path, api_key,output_folder)