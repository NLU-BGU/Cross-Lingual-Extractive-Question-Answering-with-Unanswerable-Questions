import json

from torch.utils.data import DataLoader, Dataset

import torch
import GPUtil
import os
import logging
from typing import List, Dict

PROMPT_TYPES = ["Regular-Prompt", "Hint-Prompt", "Hint-Translate-Prompt",
                'Hint-Translate-Prompt_Ablation', "Answerability"]
LANGUAGE_DICT = {
    "ar": "Arabic",
    "as": "Assamese",
    "bho": "Bhojpuri",
    "bn": "Bengali",
    "brx": "Bodo",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "gbm": "Garhwali",
    "gom": "Goan Konkani",
    "gu": "Gujarati",
    "hi": "Hindi",
    "hne": "Chhattisgarhi",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "mai": "Maithili",
    "ml": "Malayalam",
    "mni": "Manipuri",
    "mr": "Marathi",
    "mwr": "Marwari",
    "or": "Odia",
    "pa": "Punjabi",
    "ps": "Pashto",
    "ro": "Romanian",
    "ru": "Russian",
    "sa": "Sanskrit",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tr": "Turkish",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese",
    "he": "Hebrew",
}


def get_instruction(prompt_dict, prompt_type):
    if prompt_type in ["Ablation1", "Ablation1-CoT"]:
        return prompt_dict[f"instructions-Hint-Prompt"]
    elif prompt_type in ["Ablation2", "Ablation2-CoT"]:
        return prompt_dict["instructions-Regular-Prompt"]
    else:
        return prompt_dict[f"instructions-{prompt_type.replace('-CoT', '')}"]


def get_data_type_instances(raw_data, data_type):
    if data_type == "un-answerable":
        return [elem for elem in raw_data.dataset if elem['answerable'] == 'no']
    elif data_type == "answerable":
        return [elem for elem in raw_data.dataset if elem['answerable'] == 'yes']
    elif data_type == "all":
        return [elem for elem in raw_data.dataset]
    else:
        raise Exception(f"unrecognized data_type: {data_type}")


def make_demo(item, prompt, instruction=None, answer_related_prompts=None, test=False, language1=None, language2=None):
    prompt = prompt.replace("{INST}", instruction)
    prompt = prompt.replace("{HINT_ADD}", answer_related_prompts['instructions-Hint-additions'])

    prompt = prompt.replace("{P}", item["Passage"])
    prompt = prompt.replace("{Q}", item["Question"])
    if not test:
        prompt = prompt.replace("{LANG}", LANGUAGE_DICT['en'])
        prompt = prompt.replace("{LANG1}", LANGUAGE_DICT['en'])
        prompt = prompt.replace("{LANG2}", LANGUAGE_DICT['en'])
        prompt = prompt.replace("{A}", answer_related_prompts['answer_format'])
        prompt = prompt.replace("{FIN_A}", item['Answer'])
        prompt = prompt.replace("{CoT}", item['CoT'])
        prompt = prompt.replace("{NO_ANSWER}", answer_related_prompts['no-answer-response'])
    else:
        if language1:
            prompt = prompt.replace("{LANG}", LANGUAGE_DICT[language2])
            prompt = prompt.replace("{LANG1}", LANGUAGE_DICT[language1])
            prompt = prompt.replace("{LANG2}", LANGUAGE_DICT[language2])
        prompt = prompt.replace("{A}", "")
        prompt = f"{prompt}\n {answer_related_prompts['prompt_suffix']}"
    return prompt.strip()


def construct_prompts(prompt_dict: Dict, raw_data: List[Dict], zero_shot: bool, data_type: str, prompt_variant: str,
                      demo_variant: str = None, language1=None, language2=None):
    """
    prompt_dict: dictionary with prompt-related information (instructions, demonstrations, etc.)
    raw_data: the actual current instances
    zero_shot: whether zero shot
    data_type: "answerable" or "un-answerable"
    prompt_variant: either one of "variant1", "variant2", "variant3"
    demo_variant: (relevant for the few-shot experiments) which icl examples variant to take (either one of "1", "2", "3")
    """
    # get relevant raw data (either answerable or un-answerable)
    raw_data = get_data_type_instances(raw_data, data_type)
    # get relevant prompt types
    if zero_shot:
        relevant_prompt_types = [p for p in PROMPT_TYPES if not p.endswith("CoT") and not "Ablation" in p]
    else:
        relevant_prompt_types = [p for p in PROMPT_TYPES if p != "CoT-Prompt"]
    # get relevant prompt_suffix (in few-shot - prompt ends with "Answer:")
    prompt_suffix = "" if zero_shot else "Answer:"
    # get relevant prompt_stucture (in few shot - starts with "Instructions:" whereas in zero shot - directly starts with the actual instructions)
    prompt_stucture = prompt_dict['demo_prompt_zero_shot'] if zero_shot else prompt_dict['demo_prompt_few_shot']
    # get all instances' prompts
    all_prompts = []
    answers = []
    for instance in raw_data:
        instance_item = {'Passage': instance['context'],
                         'Question': instance['question'],
                         'Answer': instance['answer']}
        updated_instance = {'id': instance['id']}
        # updated_instance.update(json.loads(instance['additional_data']))
        for prompt_type in relevant_prompt_types:
            # get relevant instructions (the replace - to also treat the CoT versions in the few-shot setting)
            instruction = get_instruction(prompt_dict, prompt_type)

            head_prompt = ""
            answer_related_prompts = {
                'answer_format': prompt_dict['CoT-format'] if prompt_type.endswith("CoT") else prompt_dict[
                    'non-CoT-format'],
                'prompt_suffix': prompt_suffix,
                'instructions-Hint-additions': prompt_dict['instructions-Hint-additions'][prompt_variant],
                'no-answer-response': prompt_dict['no-answer-response'][
                    prompt_variant] if not "Answerability" in prompt_type else 'unanswerable'}
            # Generate the demonstration part (for the few-shot)
            if not zero_shot:
                curr_demos_variant = prompt_dict['demos'][f'demos-v{demo_variant}']
                if "Answerability" in prompt_type:  # replace answerable demonstration's answer to "answerable"
                    relevant_demos = [{key: value if key != "Answer" else "answerable." for key, value in
                                       curr_demos_variant['answerable-1'].items()}]
                else:
                    relevant_demos = [curr_demos_variant['answerable-1'], curr_demos_variant['answerable-2'],
                                      curr_demos_variant['un-answerable']]

                for demo in relevant_demos:
                    curr_prompt_demo = make_demo(item=demo,
                                                 prompt=prompt_stucture,
                                                 instruction=instruction,
                                                 answer_related_prompts=answer_related_prompts,
                                                 test=False,
                                                 language1=language1,
                                                 language2=language2)

                    head_prompt += curr_prompt_demo
                    head_prompt += prompt_dict["demo_sep"]

            # Generate the actual instance part
            head_prompt += make_demo(item=instance_item,
                                     prompt=prompt_stucture,
                                     instruction=instruction,
                                     answer_related_prompts=answer_related_prompts,
                                     test=True,
                                     language1=language1,
                                     language2=language2
                                     )

            updated_instance.update({prompt_type: head_prompt})
        all_prompts.append(updated_instance)
        answers.append(instance['answer'])

    return all_prompts, answers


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
                    answer_start = int(answers[0]['answer_start']) if qa['answers'] else -1
                    answer_end = answer_start + len(answers[0]['text']) if qa['answers'] else -1
                    items.append({
                        'context': context,
                        'question': question,
                        'answer': answers[0]['text'],
                        'id': qid,
                        'answerable': answerable,
                        'answer_start': answer_start,
                        'answer_end': answer_end
                    })
        return items


def formatting_prompts_func(data_point,for_training=False):
    answer = data_point["answer"] if data_point["answer"] else "unanswerable"
    data_point["answer"] = answer
    if not for_training:
        data_point["text"] = f"""### Context: {data_point["context"]}
### Question: {data_point["question"]}
### Answer: {answer}\n """
        data_point["answer"] = answer
    else:
        data_point["text"] = f"""### Context: {data_point["context"]}
### Question: {data_point["question"]}
"""

    return data_point



class QADataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def create_data_loader(file_path, batch_size=2):
    raw_data = load_data(file_path)
    dataset = QADataset(raw_data)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

