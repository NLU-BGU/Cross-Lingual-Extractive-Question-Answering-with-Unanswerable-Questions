import json
import os
import re
import string
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM
import argparse
from tqdm import tqdm
from collections import Counter
from preprocessing.utils import get_max_memory ,get_uncertainty_method,set_seed # Assume these are the needed functions
from preprocessing.utils import UNCERTAINTY_METHODS
from preprocessing.evaluating import compute_metrics_answerability, compute_metrics,clean_output
from preprocessing.data_processing import create_data_loader,construct_prompts
from preprocessing.data_processing import PROMPT_TYPES,LANGUAGE_DICT
import re
import torch.nn.functional as F
from lm_polygraph.utils.model import WhiteboxModel
from lm_polygraph.utils.manager import estimate_uncertainty
from lm_polygraph.estimators import *
import logging

# Suppress all logs below WARNING from external libraries
logging.getLogger("lm_polygraph").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("accelerate").setLevel(logging.WARNING)
logging.getLogger("datasets").setLevel(logging.WARNING)



def get_responses_unanswerable_questions_squad(p_variant, data_type, batch_size, n_instances, CoT_prompt,
                                               binary_answerability_prompt, prompt_suffix, k_beams, output_max_length,
                                               max_len,
                                               return_only_generated_text, tokenizer, model, data_file, demo_variant,
                                               uncertainty_method,language1=None,language2=None):
    responses = {"ids": [], "Passage": [], "Question": [], "Answer": []}
    for prompt_type in PROMPT_TYPES:
        responses[prompt_type] = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load prompts
    def squad_Passage(full_prompt):
        # Check if "Passage:" and "Question:" exist in the string
        passage_start = full_prompt.find("Passage:")
        question_start = full_prompt.find("Question:")

        if passage_start == -1 or question_start == -1 or passage_start > question_start:
            # If "Passage:" or "Question:" is not found, or their order is incorrect
            return None  # or return an empty string or raise an exception, based on your needs

        # Extract and clean the passage
        return full_prompt[passage_start + len("Passage:"):question_start].strip()
    def squad_Question(full_prompt):
        return full_prompt[full_prompt.index("Question:"):].replace("Question:", "").strip()

    with open("prompts/squad.json", 'r') as f:
        prompt_dict = json.load(f)
    data_loader = create_data_loader(data_file, batch_size)
    data, answers = construct_prompts(prompt_dict, data_loader, zero_shot=False, data_type=data_type,
                                      prompt_variant=p_variant, demo_variant=demo_variant, language1=language1,language2=language2)
    responses['Answer'] = answers
    if n_instances is not None:
        data = data[:n_instances]

    n_batches = int(np.ceil(len(data) / batch_size))
    for batch_i in tqdm(range(n_batches), desc="Processing batches"):
        curr_data = data[batch_i * batch_size:(batch_i + 1) * batch_size]
        responses["ids"].extend([sample["id"] for sample in curr_data])
        # Process different types of prompts
        for prompt_type in PROMPT_TYPES:
            if prompt_type =="Answerability":
                continue
            responses[prompt_type].extend(
                HF_request([sample[prompt_type] for sample in curr_data], k_beams, tokenizer, model, output_max_length,
                           max_len,
                           prompt_suffix, return_only_generated_text, uncertainty_method))


        if binary_answerability_prompt:
            # Add the answerability prompt to the responses

            responses["Answerability"].extend(
                HF_request([sample['Answerability'] for sample in curr_data], k_beams, tokenizer, model,
                           output_max_length, max_len,
                           prompt_suffix, return_only_generated_text,uncertainty_method))
        else:
            responses["Answerability"].extend([""] * len(curr_data))

        responses["Passage"].extend([squad_Passage(sample['Regular-Prompt']) for sample in curr_data])
        responses["Question"].extend([squad_Question(sample['Regular-Prompt']) for sample in curr_data])
    return responses


def HF_request(prompts, k_beams, tokenizer, model, output_max_length, max_len, prompt_suffix,
               return_only_generated_text, ue_method):
    # Apply prompt suffix if needed
    prompts = [f"{p}{prompt_suffix}" if not p.strip().endswith(prompt_suffix) else p for p in prompts]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tokenize prompts
    input_encoding = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )
    input_ids = input_encoding["input_ids"].to(device)
    attention_mask = input_encoding["attention_mask"].to(device)

    # Generate outputs
    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        num_return_sequences=k_beams,
        max_new_tokens=output_max_length,
        output_scores=True,
        return_dict_in_generate=True,
        num_beams=k_beams,
        early_stopping=True
    )

    sequences = outputs.sequences

    if hasattr(model.model.base_model.config, "model_type") and model.model.base_model.config.model_type in ["t5", "bart", "led"]:
        outputs_sequences = sequences.to("cpu")
        generated_tokens = sequences
    else:
        outputs_sequences = sequences[:, input_ids.shape[1]:].to("cpu")
        generated_tokens = sequences[:, input_ids.shape[1]:]

    decoded_outputs = tokenizer.batch_decode(outputs_sequences, skip_special_tokens=True)

    # Estimate uncertainty per prompt (only one result per prompt, duplicated k_beams times)
    return_dicts = []
    for i, prompt in enumerate(prompts):
        ue_result = estimate_uncertainty(model, ue_method, input_text=prompt)
        decoded_beams = decoded_outputs[i * k_beams: (i + 1) * k_beams]
        token_beams = generated_tokens[i * k_beams: (i + 1) * k_beams].tolist()
        confidence = ue_result.uncertainty
        beam_confidences = [confidence] * k_beams  # one UE per prompt, apply same to all beams

        return_dict = {
            "outputs": decoded_beams,
            "confidence": beam_confidences,
        }

        if not return_only_generated_text:
            return_dict.update({
                "generation_tokens": token_beams,
                "input_text": ue_result["input_text"],
                "estimator": ue_result["estimator"],
                "model_path": ue_result["model_path"]
            })

        return_dicts.append(return_dict)

    return return_dicts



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


def parse_args():
    parser = argparse.ArgumentParser(description="Run the QA model evaluation.")
    parser.add_argument("--model_name", type=str, default="allenai/llama-2-7b",
                        help="Model identifier for Hugging Face Transformer")
    parser.add_argument("--data_file", type=str, required=True, help="File path for dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for processing")
    parser.add_argument("--p_variant", type=str, default="variant1", choices=["variant1", "variant2", "variant3"],
                        help="Type of prompt to use")
    parser.add_argument("--max_length", type=int, default=50, help="Maximum length of generated responses")
    parser.add_argument("--max_len", type=int, default=2024, help="Maximum length of the input window")
    parser.add_argument("--k_beams", type=int, default=1, help="Number of beams for beam search in generation")
    parser.add_argument("--return_only_generated_text", action='store_true',
                        help="Return only the generated text, not the full output dict")
    parser.add_argument("--save_model", action='store_true', help="Flag to save the model and tokenizer")
    parser.add_argument("--n_instances", type=int, default=None, help="Number of instances to process for testing")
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
    parser.add_argument("--uncertainty_method", type=str, default="ClaimConditionedProbability",
                        choices=UNCERTAINTY_METHODS,
                        help="Uncertainty estimation method to use (class name from lm_polygraph.estimators)")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(42)
    ue_method = get_uncertainty_method(args.uncertainty_method)
    print("Selected uncertainty method:", args.uncertainty_method)
    datasets_list = get_all_relevant_datasets(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name, device_map="auto", torch_dtype=torch.float16)
        model.config.pad_token_id = tokenizer.eos_token_id
        model = WhiteboxModel(model, tokenizer=tokenizer)
        model.model_type="Seq2SeqLM"
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(args.model_name, device_map="auto", torch_dtype=torch.float16)
        model.config.pad_token_id = tokenizer.eos_token_id
        model = WhiteboxModel(model, tokenizer=tokenizer)
        model.model_type="CausalLM"

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if args.save_model:
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print("Model and tokenizer saved to:", args.output_dir)
    # model.eval()

    for dataset in datasets_list:
        responses = dataset['get_data_function'](
            p_variant=args.p_variant,
            data_type=dataset['type'],
            batch_size=args.batch_size,
            n_instances=args.n_instances,
            CoT_prompt=args.CoT_prompt,
            binary_answerability_prompt=args.binary_answerability_prompt,
            prompt_suffix=args.prompt_suffix,
            k_beams=args.k_beams,
            output_max_length=args.max_length,
            max_len=args.max_len,
            return_only_generated_text=args.return_only_generated_text,
            tokenizer=tokenizer,
            model=model,
            data_file=args.data_file,
            demo_variant=args.demo_variant,
            language1=args.language1,
            language2=args.language2,
            uncertainty_method=ue_method,

        )
        metrics = {}
        # Dictionary structure for predictions for each prompt type
        all_predictions = {}
        for prompt_type in PROMPT_TYPES:
            all_predictions[prompt_type] = {}

        references = responses['Answer']
        qids = responses['ids']
        for prompt_type in all_predictions:
            confidences = [response['confidence'][0] for response in responses[prompt_type]]  # assuming 1 beam
            predictions = clean_output(responses[prompt_type])

            # Store predictions and confidences as dicts
            prediction_dict = dict(zip(qids, predictions))
            confidence_dict = dict(zip(qids, confidences))

            all_predictions[prompt_type] = prediction_dict  # store only predictions

            # Save predictions
            with open(os.path.join(args.output_dir, f'predictions_{prompt_type}.json'), 'w') as f:
                json.dump(prediction_dict, f, indent=4)

            # Save confidences
            with open(os.path.join(args.output_dir, f'confidence_{prompt_type}.json'), 'w') as f:
                json.dump(confidence_dict, f, indent=4)

            # Compute metrics
            metrics[prompt_type] = compute_metrics(
                list(prediction_dict.values()),
                list(confidence_dict.values()),
                references
            )
        all_predictions_answerability = {
            'Answerability': {},
        }

        for prompt_type in all_predictions_answerability:
            outputs = responses[prompt_type]  # List of dicts with 'outputs' and 'confidence'

            # ✅ Extract outputs and confidence
            predictions = clean_output(responses[prompt_type])
            confidences = [resp['confidence'][0] for resp in outputs]

            prediction_dict = dict(zip(qids, predictions))
            confidence_dict = dict(zip(qids, confidences))

            all_predictions_answerability[prompt_type] = prediction_dict

            # ✅ Save predictions and confidences
            with open(os.path.join(args.output_dir, f'predictions_{prompt_type}.json'), 'w') as f:
                json.dump(prediction_dict, f, indent=4)

            with open(os.path.join(args.output_dir, f'confidence_{prompt_type}.json'), 'w') as f:
                json.dump(confidence_dict, f, indent=4)

            # ✅ Compute metrics
            metrics[prompt_type] = compute_metrics_answerability(
                list(prediction_dict.values()),
                list(confidence_dict.values()),
                references
            )

        # ✅ Save metrics
        with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)

        print(f"Evaluation metrics: {metrics}")

    print("Predictions and metrics saved to:", args.output_dir)


if __name__ == "__main__":
    main()
