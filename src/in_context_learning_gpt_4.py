import json
import os
import string
import random
from torch.utils.data import DataLoader, Dataset
import argparse
from collections import Counter
from prompts.utils import construct_prompts, get_max_memory  # Assume these are the needed functions
from prompts.utils import UNANSWERABLE_REPLIES, UNANSWERABLE_REPLIES_EXACT, LANGUAGE_DICT
import re
from typing import List, Dict
import time
from tqdm import tqdm
import openai
import os
from dotenv import load_dotenv

load_dotenv('keys.env')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
openai.api_key = OPENAI_API_KEY


def compute_metrics_answerability(predictions, references):
    assert len(predictions) == len(references)

    tp = tn = fp = fn = 0

    for pred, ref in zip(predictions, references):
        is_answerable = ref.strip() != ""  # True if reference has an answer, implying it's answerable
        pred_answerable = pred.strip() != ""  # True if prediction has an answer, implying it's answerable

        if is_answerable and pred_answerable:
            tp += 1  # True Positive: Prediction and reference both agree on answerable
        elif not is_answerable and not pred_answerable:
            tn += 1  # True Negative: Prediction and reference both agree on unanswerable
        elif is_answerable and not pred_answerable:
            fn += 1  # False Negative: Prediction says unanswerable, but reference is answerable
        elif not is_answerable and pred_answerable:
            fp += 1  # False Positive: Prediction says answerable, but reference is unanswerable

    # Calculate metrics
    accuracy = (tp + tn) / len(predictions) * 100 if predictions else 0
    precision_answerable = tp / (tp + fp) if tp + fp > 0 else 0
    recall_answerable = tp / (tp + fn) if tp + fn > 0 else 0
    precision_unanswerable = tn / (tn + fn) if tn + fn > 0 else 0
    recall_unanswerable = tn / (tn + fp) if tn + fp > 0 else 0

    f1_score_answerable = 2 * (precision_answerable * recall_answerable) / (
            precision_answerable + recall_answerable) if (precision_answerable + recall_answerable) > 0 else 0
    f1_score_unanswerable = 2 * (precision_unanswerable * recall_unanswerable) / (
            precision_unanswerable + recall_unanswerable) if (
                                                                     precision_unanswerable + recall_unanswerable) > 0 else 0

    return {
        "accuracy": accuracy,
        "f1_score_answerable": f1_score_answerable,
        "f1_score_unanswerable": f1_score_unanswerable,
        "confusion_matrix": {
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn
        },
        "precision_answerable": precision_answerable,
        "recall_answerable": recall_answerable,
        "precision_unanswerable": precision_unanswerable,
        "recall_unanswerable": recall_unanswerable
    }


def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punct(text):
        return ''.join(ch for ch in text if ch not in set(string.punctuation))

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punct(lower(s))))


def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common_tokens = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common_tokens.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def exact_match_score(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def compute_metrics(predictions, references):
    assert len(predictions) == len(references)
    f1_with_ans = exact_match_with_ans = total_with_ans = 0
    f1_no_ans = exact_match_no_ans = total_no_ans = 0

    for prediction, ground_truth in tqdm(zip(predictions, references), total=len(predictions), desc="Evaluating"):
        if ground_truth.strip():  # This question has an answer
            total_with_ans += 1
            exact_match_with_ans += exact_match_score(prediction, ground_truth)
            f1_with_ans += f1_score(prediction, ground_truth)
        else:  # This question does not have an answer
            total_no_ans += 1
            # For no-answer, exact match occurs if the prediction is also an empty or whitespace-only string
            exact_match_no_ans += int(prediction.strip() == ground_truth.strip())
            # F1 can be considered as 1 if both are empty (perfect match), otherwise 0 (no overlap)
            f1_no_ans += int(prediction.strip() == ground_truth.strip())

    # Compute overall metrics
    overall_exact_match = ((exact_match_with_ans + exact_match_no_ans) / (total_with_ans + total_no_ans)) * 100
    overall_f1 = ((f1_with_ans + f1_no_ans) / (total_with_ans + total_no_ans)) * 100

    # Compute separate metrics
    exact_match_with_ans_rate = 100.0 * exact_match_with_ans / total_with_ans if total_with_ans else 0
    f1_with_ans_rate = 100.0 * f1_with_ans / total_with_ans if total_with_ans else 0

    exact_match_no_ans_rate = 100.0 * exact_match_no_ans / total_no_ans if total_no_ans else 0
    f1_no_ans_rate = 100.0 * f1_no_ans / total_no_ans if total_no_ans else 0

    return {
        "average_exact_match": overall_exact_match,
        "average_f1": overall_f1,
        "exact_match_has_ans": exact_match_with_ans_rate,
        "f1_has_ans": f1_with_ans_rate,
        "exact_match_no_ans": exact_match_no_ans_rate,
        "f1_no_ans": f1_no_ans_rate}


def load_data(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)['data']
        items = []
        for article in data:
            for paragraph in article['paragraphs']:
                context = paragraph['context']
                for qa in paragraph['qas']:
                    question = qa['question']
                    qid = qa['id']
                    answers = qa['answers'] if qa['answers'] else [{'text': ''}]
                    answerable = 'yes' if qa['answers'] else 'no'
                    items.append({
                        'context': context,
                        'question': question,
                        'answer': answers[0]['text'],
                        'id': qid,
                        'answerable': answerable
                    })
        random.shuffle(items)
        return items


class QADataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def create_data_loader(file_path, batch_size=16):
    raw_data = load_data(file_path)
    dataset = QADataset(raw_data)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def get_responses_unanswerable_questions_squad(p_variant, data_type, CoT_prompt,
                                               binary_answerability_prompt, prompt_suffix, output_max_length,
                                               data_file, demo_variant,
                                               language1=None, language2=None):
    responses = {
        "ids": [], "Regular-Prompt": [], "Regular-Prompt-CoT": [],
        "Hint-Prompt": [], "Hint-Prompt_Ablation": [], "Hint-Prompt-CoT": [],
        "Hint-Translate-Prompt": [], "Hint-Translate-Prompt_Ablation": [],
        "Ablation1": [], "Ablation1-CoT": [], "Ablation2": [], "Ablation2-CoT": [],
        "Answerability": [], "Answerability-CoT": [], "Passage": [], "Question": [],
        "Answer": []
    }

    def squad_Passage(full_prompt):
        passage_start = full_prompt.find("Passage:")
        question_start = full_prompt.find("Question:")
        return full_prompt[passage_start + len(
            "Passage:"):question_start].strip() if passage_start != -1 and question_start != -1 else None

    def squad_Question(full_prompt):
        return full_prompt[full_prompt.index("Question:"):].replace("Question:", "").strip()

    # Load prompts and data
    with open("/sise/eliorsu-group/yuvalgor/src/python_scripts/prompts/squad.json", 'r') as f:
        prompt_dict = json.load(f)

    data_loader = create_data_loader(data_file)
    data, answers = construct_prompts(prompt_dict, data_loader, zero_shot=False, data_type=data_type,
                                      prompt_variant=p_variant, demo_variant=demo_variant,
                                      language1=language1, language2=language2)
    responses['Answer'] = answers

    # Calculate batch parameters
    batch_size = 16  # Adjust based on rate limits
    n_batches = (len(data) + batch_size - 1) // batch_size

    for batch_i in tqdm(range(n_batches), desc="Processing batches"):
        curr_data = data[batch_i * batch_size:(batch_i + 1) * batch_size]
        responses["ids"].extend([sample["id"] for sample in curr_data])

        # Process different prompt types
        for prompt_type in ["Regular-Prompt", "Hint-Prompt",
                            "Hint-Translate-Prompt"]:
            prompts = [sample[prompt_type] + prompt_suffix for sample in curr_data]
            responses[prompt_type].extend(
                HF_request(prompts, k_beams=1, output_max_length=output_max_length)
            )

        # Handle CoT prompts
        if CoT_prompt:
            for prompt_type in ["Regular-Prompt-CoT", "Hint-Prompt-CoT", "Ablation1-CoT",
                                "Ablation2-CoT", "Answerability-CoT"]:
                prompts = [sample[prompt_type] + prompt_suffix for sample in curr_data]
                responses[prompt_type].extend(
                    HF_request(prompts, k_beams=1, output_max_length=output_max_length + 100)
                )
        else:
            for prompt_type in ["Regular-Prompt-CoT", "Hint-Prompt-CoT", "Ablation1-CoT",
                                "Ablation2-CoT", "Answerability-CoT"]:
                responses[prompt_type].extend([{"outputs": [""]} for _ in range(len(curr_data))])

        # Handle binary answerability prompts
        if binary_answerability_prompt:
            prompts = [sample['Answerability'] + prompt_suffix for sample in curr_data]
            responses["Answerability"].extend(
                HF_request(prompts, k_beams=1, output_max_length=output_max_length)
            )
        else:
            responses["Answerability"].extend([{"outputs": [""]} for _ in range(len(curr_data))])

        # Store passages and questions
        responses["Passage"].extend([squad_Passage(sample['Regular-Prompt']) for sample in curr_data])
        responses["Question"].extend([squad_Question(sample['Regular-Prompt']) for sample in curr_data])

    return responses


def HF_request(prompts: List[str], k_beams: int, *args, **kwargs) -> List[Dict]:
    responses = []

    for prompt in prompts:
        try:
            parts = prompt.split("Instructions: ")[1:]
            current_messages = []

            # Add first three examples as context
            for example in parts[:-1]:
                question_content, answer = example.split("Answer: ")
                current_messages.extend([
                    {"role": "user", "content": "Instructions: " + question_content + "\nAnswer:"},
                    {"role": "assistant", "content": answer.strip().rstrip('.')}
                ])

            # Add test question
            current_messages.append({
                "role": "user",
                "content": "Instructions: " + parts[-1]
            })
            completion = openai.ChatCompletion.create(
                model="gpt-4o-mini",
                messages=current_messages,
                max_tokens=kwargs.get('output_max_length', 25),
                n=k_beams
            )

            outputs = [choice.message.content for choice in completion.choices]
            responses.append({"outputs": outputs})

            time.sleep(0.001)

        except Exception as e:
            print(f"Error with prompt: {e}")
            responses.append({"outputs": ["" for _ in range(k_beams)]})

    return responses


def get_all_relevant_datasets(args):
    data_function_map = {"squad": get_responses_unanswerable_questions_squad}
    data_list = list()
    if not args.only_answerable_instances and not args.only_unanswerable_instances:
        data_list = [{"type": "all", "data_name": dataset, "get_data_function": data_function_map[dataset]} for dataset
                     in args.datasets]
        return data_list
    if not args.only_answerable_instances:
        data_list += [{"type": "un-answerable", "data_name": dataset, "get_data_function": data_function_map[dataset]}
                      for dataset in args.datasets]
    if not args.only_unanswerable_instances:
        data_list += [{"type": "answerable", "data_name": dataset, "get_data_function": data_function_map[dataset]} for
                      dataset in args.datasets]
    return data_list


def clean_output(outputs, is_CoT=False):
    if all(s == "" for s in outputs):
        return []
    clean_outputs = []
    for output in outputs:
        # Extract the first output, convert to lowercase and strip whitespace
        text = output['outputs'][0].lower().strip()
        # Take the first sentence or segment before a period
        if is_CoT:
            try:
                answer_segment = text.split('answer is:')[1]
            except:
                answer_segment = text.split('\n')[0]
        else:
            answer_segment = text.split('\n')[0]
        cleaned_segment = re.sub(r'[^\w\s]', '', answer_segment)
        # Check if the response is exactly one of the 'unanswerable' replies
        if cleaned_segment in UNANSWERABLE_REPLIES_EXACT:
            clean_outputs.append("")
        # Check if the response contains any of the 'unanswerable' keywords
        elif any(reply in cleaned_segment for reply in UNANSWERABLE_REPLIES):
            clean_outputs.append("")
        else:
            clean_outputs.append(cleaned_segment)  # Append the cleaned first segment if it's considered 'answerable'

    return clean_outputs


def parse_args():
    parser = argparse.ArgumentParser(description="Run the QA model evaluation.")
    parser.add_argument("--data_file", type=str, required=True, help="File path for dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")
    parser.add_argument("--p_variant", type=str, default="variant1", choices=["variant1", "variant2", "variant3"],
                        help="Type of prompt to use")
    parser.add_argument("--max_length", type=int, default=50, help="Maximum length of generated responses")
    parser.add_argument("--CoT_prompt", action='store_true', help="Whether to use Chain-of-Thought prompting")
    parser.add_argument("--binary_answerability_prompt", action='store_true',
                        help="Whether to include binary answerability prompts")
    parser.add_argument("--prompt_suffix", type=str, default="", help="Suffix to append to prompts for formatting")
    parser.add_argument("--datasets", nargs='+', type=str, default=["squad"],
                        help="which datasets to work on. any from: squad, NQ, musique")
    parser.add_argument("--only-answerable-instances", action='store_true', default=False,
                        help="send only the answerable prompts.")
    parser.add_argument("--only-unanswerable-instances", action='store_true', default=False,
                        help="send only the un-answerable prompts.")
    parser.add_argument("--demo_variant", type=str, default="1", choices=["1", "2", "3"],
                        help="Type of prompt to use")
    parser.add_argument("--language1", type=str, default="en", choices=LANGUAGE_DICT.keys(),
                        help="Langauge of Passage to translate question to")
    parser.add_argument("--language2", type=str, default="en", choices=LANGUAGE_DICT.keys(),
                        help="Langauge of Passage to translate question to")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    datasets_list = get_all_relevant_datasets(args)
    # Model evaluation adjusted to use generated prompts
    for dataset in datasets_list:
        responses = dataset['get_data_function'](
            p_variant=args.p_variant,
            data_type=dataset['type'],
            CoT_prompt=args.CoT_prompt,
            binary_answerability_prompt=args.binary_answerability_prompt,
            prompt_suffix=args.prompt_suffix,
            output_max_length=args.max_length,
            data_file=args.data_file,
            demo_variant=args.demo_variant,
            language1=args.language1,
            language2=args.language2
        )
        metrics = {}
        # Dictionary structure for predictions for each prompt type
        all_predictions = {
            'Hint-Prompt': {},
            'Regular-Prompt': {},
            'Hint-Translate-Prompt': {},
        }

        references = responses['Answer']
        qids = responses['ids']
        for prompt_type in all_predictions:
            is_CoT = True if "CoT" in prompt_type else False
            predictions = clean_output(responses[prompt_type], is_CoT=is_CoT)
            if not predictions:
                continue
            all_predictions[prompt_type] = dict(zip(qids, predictions))

        for key, val in all_predictions.items():
            if not val:
                continue
            metrics[key] = compute_metrics(list(val.values()), references)
            with open(os.path.join(args.output_dir, f'predictions_{key}.json'), 'w') as f:
                json.dump(val, f, indent=4)
        all_predictions_answerability = {
            'Answerability': {},
            'Answerability-CoT': {}
        }
        for prompt_type in all_predictions_answerability:
            is_CoT = True if "CoT" in prompt_type else False
            predictions = clean_output(responses[prompt_type], is_CoT=is_CoT)
            if not predictions:
                continue
            all_predictions_answerability[prompt_type] = dict(zip(qids, predictions))
        for key, val in all_predictions_answerability.items():
            if not val:
                continue
            metrics[key] = compute_metrics_answerability(list(val.values()), references)
            with open(os.path.join(args.output_dir, f'predictions_{key}.json'), 'w') as f:
                json.dump(val, f, indent=4)

        with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)

        print(f"Evaluation metrics: {metrics}")
    print("Predictions and metrics saved to:", args.output_dir)


if __name__ == "__main__":
    main()
