import json
import time
import openai
from openai import OpenAI

# Generate prompt for the large language model
def get_prompt(merged_sentence):
    prompt_prefix = (
        "Analyze the following video description. Identify if there are any abnormal events based on the verbs or actions described. "
        "If there are abnormalities, specify the type of anomaly. If everything appears normal, return 'normal'.\n\n"
        "Possible anomalies could include, but are not limited to the following events:\n"
        "1. Abuse\n"
        "2. Arrest\n"
        "3. Fire\n"
        "4. Assault\n"
        "5. Traffic Accident\n"
        "6. Burglary\n"
        "7. Explosion\n"
        "8. Fighting\n"
        "9. Robbery\n"
        "10. Shooting\n"
        "11. Stealing\n"
        "12. Shoplifting\n"
        "13. Vandalism\n"
        "14. Water Incident\n"
        "15. Object Falling\n"
        "16. People Falling\n\n"
        "If you detect any of the above or other abnormal actions/events in the description, please specify the exact type of anomaly. "
        "If no abnormalities are found, return 'normal'.\n\n"
    )
    
    prompt_suffix = """\n\nInstructions for determining abnormalities:
    1. Look for any unusual, out-of-the-ordinary actions or events described in the sentence.
    2. If you find any abnormalities, provide a specific description of the anomaly. For example, 'person acting strangely', 'object falling unexpectedly', or 'traffic accident'.
    3. If the description seems like a typical sequence of actions, simply return 'normal'.
    4. Focus on the actions and events described in the text. Do not consider emotions or moods—just actions/events.
    5. You only need to return the exception category, no interpretation or analysis required
    """

    return f"{prompt_prefix}{merged_sentence}{prompt_suffix}"

# Call the LLM to generate anomaly analysis (with automatic retry)
def annotate(merged_sentence, api_key, max_retries=3):
    openai.api_key = api_key  # Set the API key
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    summary_prompt = get_prompt(merged_sentence)

    retries = 0
    while retries < max_retries:
        try:
            dense_caption_summary = client.chat.completions.create(
                model="qwen-max",
                messages=[{"role": "user", "content": summary_prompt}]
            )
            # Get the response content
            result = ''.join(choice.message.content for choice in dense_caption_summary.choices)
            # If the response contains "normal", return "normal"
            if "normal" in result.lower():
                return "normal"
            else:
                # Extract anomaly type, e.g., "person acting unusually"
                anomaly_type = result.split("Type of Anomaly:")[-1].strip()
                return anomaly_type
        except Exception as e:
            print(f"API request failed (attempt {retries + 1}): {str(e)}")
            retries += 1
            time.sleep(2)  # Wait 2 seconds before retrying

    print("API failed 3 times, skipping this sentence.")
    return "generation_failed"

# Process JSON data and store results
def process_json_and_annotate(input_file, output_file, api_key):
    with open(input_file, 'r', encoding='utf-8') as file:
        json_data = json.load(file)

    print(f"Total number of videos to process: {len(json_data)}")

    result_data = {}
    total_fragments = 0
    normal_fragments = 0
    abnormal_fragments = 0
    failed_fragments = 0
    failed_details = []

    for key, value in json_data.items():
        sentences = value.get("sentences", [])
        segment_results = []

        for idx, sentence in enumerate(sentences):
            total_fragments += 1
            anomaly_result = annotate(sentence, api_key)

            if anomaly_result == "generation_failed":
                failed_fragments += 1
                segment_results.append(None)
                failed_details.append({
                    "video_id": key,
                    "sentence_index": idx,
                    "sentence": sentence
                })
            elif anomaly_result == "normal":
                normal_fragments += 1
                segment_results.append("normal")
            else:
                abnormal_fragments += 1
                segment_results.append(anomaly_result)

            print(f"{key} - Segment {idx}: {anomaly_result}")

        # Add the `category` field for each video
        value["category"] = segment_results
        result_data[key] = value

    print(f"\nTotal segments: {total_fragments}")
    print(f"Normal segments: {normal_fragments}")
    print(f"Abnormal segments: {abnormal_fragments}")
    print(f"Failed segments: {failed_fragments}")
    if failed_fragments > 0:
        print("Details of failed segments:")
        for failure in failed_details:
            print(f"Video ID: {failure['video_id']}, Sentence Index: {failure['sentence_index']}, Content: {failure['sentence']}")

    # Save the updated results to the output file
    with open(output_file, 'w', encoding='utf-8') as file:
        json.dump(result_data, file, ensure_ascii=False, indent=4)

# Example usage:
api_key = ""
input_file = r'test_MSAD.json'
output_file = r"now_result.json"
process_json_and_annotate(input_file, output_file, api_key)
