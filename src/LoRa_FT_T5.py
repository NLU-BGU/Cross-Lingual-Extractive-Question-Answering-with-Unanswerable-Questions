import argparse
import json
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AdamW
from transformers import get_linear_schedule_with_warmup
import numpy as np
import os
from tqdm.auto import tqdm
from torch.utils.data import Dataset
import re
import string
from collections import Counter
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from peft import PeftModel, PeftConfig
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.nn.utils.rnn import pad_sequence
import gc
from transformers import BitsAndBytesConfig
from bitsandbytes.optim import AdamW8bit
from accelerate import Accelerator
import torch.nn.functional as F
from preprocessing.utils import get_uncertainty_method,set_seed
from preprocessing.data_processing import create_data_loader
from preprocessing.evaluating import compute_metrics
from preprocessing.utils import UNCERTAINTY_METHODS
from lm_polygraph.utils.model import WhiteboxModel
from lm_polygraph.utils.manager import estimate_uncertainty
from lm_polygraph.utils.generation_parameters import GenerationParameters

def extract_lora_params(model):
    # Extract LoRA parameters based on a naming convention or specific layers
    lora_params = {name: param for name, param in model.named_parameters() if 'lora' in name}
    return lora_params


def save_model_with_lora(model, tokenizer, output_dir, accelerator):
    if accelerator.is_main_process:
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
    accelerator.wait_for_everyone()

def setup_optimizer_and_scheduler(model, train_loader, args):
    # Example of potentially different treatment for LoRA parameters
    # Assuming LoRA parameters are identifiable by a unique name component, e.g., 'lora'
    lora_params = [p for n, p in model.named_parameters() if 'lora' in n and p.requires_grad]

    if not lora_params:
        raise ValueError("No identifiable LoRA parameters found in the model.")

    # Create the 8-bit AdamW optimizer configured only for the LoRA parameters
    optimizer = AdamW8bit(lora_params, lr=args.learning_rate)

    # Calculate the total number of training steps which the scheduler will use
    total_steps = len(train_loader) * args.num_train_epochs

    # Setup the learning rate scheduler with warmup
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,  # Number of warmup steps, modify as needed
        num_training_steps=total_steps  # Total steps calculated from the number of epochs and data loader
    )

    return optimizer, scheduler

def build_input(question, context):
    return f"question: {question} context: {context}"


def train(model, train_dataloader, optimizer, scheduler, device, accelerator, tokenizer, max_length=512):
    model.train()
    total_loss = 0
    progress_bar = tqdm(train_dataloader, desc="Training", leave=False)

    for batch in progress_bar:
        optimizer.zero_grad()

        contexts = batch['context']
        questions = batch['question']
        answers = batch['answer']

        # Build inputs consistently with eval
        input_texts = [build_input(q, c) for q, c in zip(questions, contexts)]

        inputs = tokenizer(
            input_texts,
            max_length=max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )

        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                answers,
                max_length=max_length,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )['input_ids']

        labels[labels == tokenizer.pad_token_id] = -100

        inputs = {k: v.to(device) for k, v in inputs.items()}
        labels = labels.to(device)

        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        accelerator.backward(loss)

        total_loss += loss.item()
        optimizer.step()
        scheduler.step()

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(train_dataloader)

def evaluate_and_compute_metrics(model, tokenizer, dataloader, device, output_dir, path, ue_method):
    predictions_dict = {}
    confidence_dict = {}
    references_dict = {}

    for batch in tqdm(dataloader, desc="Generating predictions"):
        contexts = batch["context"]
        questions = batch["question"]
        answers = batch["answer"]
        qids = batch["id"]

        for context, question, answer, qid in zip(contexts, questions, answers, qids):
            input_text = build_input(question, context)

            # Tokenize input
            tokenized = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True)
            tokenized = {k: v.to(device) for k, v in tokenized.items()}

            # Generate prediction from the model directly
            with torch.no_grad():
                outputs = model.model.generate(input_ids=tokenized['input_ids'], attention_mask=tokenized['attention_mask'])
                # outputs is a tensor, decode the first sequence
                prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Compute uncertainty using the same input_text
            ue_result = estimate_uncertainty(
                model,
                ue_method,
                input_text=input_text
            )

            # Store results
            predictions_dict[qid] = prediction
            confidence_dict[qid] = ue_result.uncertainty
            references_dict[qid] = answer

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Save predictions and confidences
    with open(os.path.join(output_dir, path), "w") as f:
        json.dump(predictions_dict, f, indent=2)
    with open(os.path.join(output_dir, "confidence.json"), "w") as f:
        json.dump(confidence_dict, f, indent=2)

    # Align data by qid
    sorted_qids = sorted(predictions_dict.keys())
    predictions = [predictions_dict[qid] for qid in sorted_qids]
    confidences = [confidence_dict[qid] for qid in sorted_qids]
    references = [references_dict[qid] for qid in sorted_qids]

    # Compute metrics
    metrics = compute_metrics(predictions, confidences, references)
    print(f"Evaluated metrics: {metrics}")

    return metrics


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="google/flan-t5-xl",
                        help="Pre-trained model name or path")
    parser.add_argument("--train_data_path", type=str, help="Path to the training data file")
    parser.add_argument("--val_data_path", type=str, help="Path to the validation data file")
    parser.add_argument("--output_dir", type=str, default="./model_output",
                        help="Directory to save the fine-tuned model")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs")
    parser.add_argument("--per_device_train_batch_size", type=int, default=8,
                        help="Batch size per device during training")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=8,
                        help="Batch size per device during evaluation")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Initial learning rate for Adam optimizer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for initialization")
    parser.add_argument("--do_train", action="store_true", help="Whether to run training")
    parser.add_argument("--do_eval", action="store_true", help="Whether to run evaluation")
    parser.add_argument("--lora_r", type=int, default=64, help="Rank of LoRA matrices")
    parser.add_argument("--lora_alpha", type=int, default=32, help="Scaling factor for LoRA matrices")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="Dropout rate for LoRA adapters")
    parser.add_argument("--lora_bias", type=str, default="none", help="Bias option for LoRA")
    parser.add_argument("--uncertainty_method", type=str, default="ClaimConditionedProbability",
                        choices=UNCERTAINTY_METHODS,
                        help="Uncertainty estimation method to use (class name from lm_polygraph.estimators)")
    args = parser.parse_args()
    return args

def main():
    args = get_args()
    set_seed(args.seed)

    torch.cuda.empty_cache()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("*****cuda*****" if torch.cuda.is_available() else "*****cpu*****")
    token = os.environ.get("HF_TOKEN", None)
    max_memory = {i: '46000MB' for i in range(torch.cuda.device_count())}
    ue_method = get_uncertainty_method(args.uncertainty_method)
    print("Selected uncertainty method:", args.uncertainty_method)
    if args.do_train:
        # Only load training data, prepare data loader, optimizer, and scheduler if training is enabled
        accelerator = Accelerator()
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_auth_token=token)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            args.model_name_or_path,
            device_map='auto',
            max_memory=max_memory,
            torch_dtype=torch.bfloat16,
            use_auth_token=token,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type='nf4'
            ),
        )
        # Define LoRA Config
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q", "v", "k", "out"],
            lora_dropout=args.lora_dropout,
            bias=args.lora_bias,
            task_type=TaskType.SEQ_2_SEQ_LM
        )
        model = prepare_model_for_kbit_training(model)
        # add LoRA adaptor
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        model.to(device)
        train_loader = create_data_loader(args.train_data_path,args.per_device_train_batch_size)
        optimizer, scheduler = setup_optimizer_and_scheduler(model, train_loader, args)
        model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
        print("Starting training...")
        for epoch in range(args.num_train_epochs):
            print(f"Epoch {epoch + 1}/{args.num_train_epochs}")
            train_loss = train(model, train_loader, optimizer, scheduler, device,accelerator,tokenizer)
            print(f"Training loss: {train_loss}")

        save_model_with_lora(model, tokenizer, args.output_dir, accelerator)
        print("Training completed.")
        del model
        del train_loader
        del optimizer
        del scheduler
        torch.cuda.empty_cache()
        gc.collect()
    if args.do_eval:
        print("Preparing for evaluation...")
        torch.cuda.empty_cache()

        if not args.do_train:  # If only doing evaluation
            print(f"Loading model from {args.model_name_or_path}")

            config = PeftConfig.from_pretrained(args.model_name_or_path, token=token)

            # Load base model first (same as used in training)
            base_model_name = config.base_model_name_or_path  # Extract base model
            print(f"Loading base model: {base_model_name}")

            tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=token)

            # Load model without quantization for evaluation
            model = AutoModelForSeq2SeqLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16,
                token=token,
                device_map='auto',
                max_memory=max_memory
            )

            # Apply LoRA adapter
            model = PeftModel.from_pretrained(model, model_id=args.model_name_or_path)
        else:  # If evaluating after training (loading from output_dir)
            config = PeftConfig.from_pretrained(args.output_dir, use_auth_token=token)
            tokenizer = AutoTokenizer.from_pretrained(args.output_dir, use_auth_token=token)

            base_model_name = config.base_model_name_or_path  # Extract base model
            print(f"Loading base model: {base_model_name}")

            model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name, use_auth_token=token)
            model = prepare_model_for_kbit_training(model)
            model = PeftModel.from_pretrained(model=model, model_id=args.output_dir, device_map={"": 0})


        model = WhiteboxModel(
            model=model,  # your trained LoRA + quantized model
            tokenizer=tokenizer,
            model_path=args.output_dir,
            model_type="Seq2SeqLM",
        )


        # Load evaluation dataset
        val_loader = create_data_loader(args.val_data_path,args.per_device_eval_batch_size)

        print("Starting evaluation...")

        metrics = evaluate_and_compute_metrics(model, tokenizer, val_loader, device,
                                               args.output_dir, 'predictions.json',ue_method)

        os.makedirs(os.path.dirname(args.output_dir), exist_ok=True)
        with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f)

        print("Evaluation completed.")


if __name__ == "__main__":
    main()

