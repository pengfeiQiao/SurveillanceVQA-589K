import json
import os
import openai
import time
from openai import OpenAI

# Generate prompt words for the large model
def get_prompt(manual_annotation, llava_captions):
    prompt_prefix_1 = (
        "Generate a detailed and accurate description of a video based on the given ground-truth video caption and multiple frame-level captions. "
        "Use the following details to create a clear and complete narrative:\n"
    )
    prompt_prefix_2 = "\nGround-truth Video Caption: "
    prompt_prefix_3 = "\nFrame-level Captions: "
    prompt_suffix = """\n\nInstructions for writing the detailed description:
    1. Focus on describing key visual details such as appearance, motion, sequence of actions, objects involved, and interactions between elements in the video.
    2. Check for consistency between the ground-truth caption and frame-level captions, and prioritize details that match the ground-truth caption. Ignore any conflicting or irrelevant details from the frame-level captions.
    3. Leave out any descriptions about the atmosphere, mood, style, aesthetics, proficiency, or emotional tone of the video.
    4. Make sure the description is no more than 20 sentences.
    5. Combine and organize information from all captions into one clear and detailed description, removing any repeated or conflicting details.
    6. Emphasize important points like the order of events, appearance and actions of people or objects, and any significant changes or movements.
    7. Do not mention that the information comes from ground-truth captions or frame-level captions.
    8. Give a brief yet thorough description, highlighting the key visual and temporal details while keeping it clear and easy to understand.
    Use your intelligence to combine and refine the captions into a brief yet informative description of the entire video."""

    return f"{prompt_prefix_1}{prompt_prefix_2}{manual_annotation}{prompt_prefix_3}{llava_captions}{prompt_suffix}"

# Call the large model to generate descriptions (with automatic retry)
def annotate(manual_annotation, llava_captions, api_key, max_retries=3):
    openai.api_key = api_key  # Set the API key
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    summary_prompt = get_prompt(manual_annotation, llava_captions)

    retries = 0
    while retries < max_retries:
        try:
            dense_caption_summary = client.chat.completions.create(
                model="qwen-turbo",
                messages=[{"role": "user", "content": summary_prompt}],
                temperature=0.8
            )
            return ''.join(choice.message.content for choice in dense_caption_summary.choices)
        except Exception as e:
            print(f"API Request failed (the {retries+1} time)：{str(e)}")
            retries += 1
            time.sleep(2)  # Wait for 2 seconds and then try again

    print(f"The API failed three times. Skip this sentence.")
    return "Generation failed"

# Process the data and save the JSON file
def process_videos(english_caption_path, video_description_folder, output_folder, api_key):
    english_caption_data = load_json(english_caption_path)
    os.makedirs(output_folder, exist_ok=True)  # Make sure the output folder exists

    # Statistical information
    total_videos = len(english_caption_data)
    total_sentences = 0
    successful_requests = 0
    failed_requests = 0
    generated_json_files = 0

    for video_idx, (video_key, details) in enumerate(english_caption_data.items(), start=1):
        sentences = details["sentences"]
        updated_sentences = []  # Store the merged sentences

        for sentence_idx, sentence in enumerate(sentences, start=1):
            total_sentences += 1
            description_file = os.path.join(video_description_folder, f"{video_key}_{sentence_idx}.mp4.json")

            llava_captions = "null"
            if os.path.exists(description_file):
                llava_data = load_json(description_file)
                llava_captions = llava_data.get("description", "null")

            print(f"\nThe {sentence_idx} sentence of the {video_idx} video is being processed")
            print(f"The manually marked sentence is:{sentence}")
            print(f"The sentence obtained by the llava large model is：{llava_captions}")

            # Call the API to generate a detailed description
            dense_caption = annotate(sentence, llava_captions, api_key)

            if dense_caption == "Generation failed":
                failed_requests += 1
            else:
                successful_requests += 1

            print(f"The result after the fusion of the large model is:{dense_caption}")
            print("-" * 80)

            updated_sentences.append(dense_caption)

        # Update the JSON data and save it
        english_caption_data[video_key]["sentences"] = updated_sentences
        output_file_path = os.path.join(output_folder, f"{video_key}.json")

        with open(output_file_path, "w", encoding="utf-8") as f:
            json.dump({video_key: english_caption_data[video_key]}, f, ensure_ascii=False, indent=2)

        print(f"The fusion result has been saved to {output_file_path}")
        generated_json_files += 1

    # Output statistical information
    print("\nProcessing completed! The statistical information is as follows:")
    print(f"Total number of processed videos:{total_videos}")
    print(f"Total processing sentences quantity:{total_sentences}")
    print(f"Number of successful requests:{successful_requests}")
    print(f"Number of failed requests:{failed_requests}")
    print(f"The final number of generated JSON files:{generated_json_files}")

# Read the JSON file
def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)

# Main function
def main():
    api_key = ""  # Please replace it with your actual API key
    english_caption_path = "NWPU_Train.json"
    video_description_folder = "llava_desc/NWPU_Train"
    output_folder = "output/NWPU_Train"  # Specify the output folder

    process_videos(english_caption_path, video_description_folder, output_folder, api_key)

if __name__ == "__main__":
    main()
