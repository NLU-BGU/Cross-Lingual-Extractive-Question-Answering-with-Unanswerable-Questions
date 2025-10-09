import argparse
import json
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import T5Tokenizer, T5ForConditionalGeneration, AdamW, get_linear_schedule_with_warmup, AutoTokenizer, \
    AutoModelForSeq2SeqLM
import random
import numpy as np
import os
from collections import Counter
import string
import re
from tqdm.auto import tqdm
from preprocessing.data_processing import create_data_loader
from preprocessing.evaluating import compute_metrics_simple
from preprocessing.utils import set_seed, clean_output


MAX_LENGTH = 2024
def evaluate(model, tokenizer, dataloader, device, path='predictions.json'):
    model.eval()
    predictions = []
    references = []
    predictions_dict = {}
    for batch in tqdm(dataloader, desc="Generating predictions"):
        question_texts = batch['question']
        context_texts = batch['context']
        inputs = tokenizer(context_texts, question_texts, padding=True, truncation=True, max_length=MAX_LENGTH,
                           return_tensors="pt")
        qids = batch['qid']
        inputs = {key: val.to(device) for key, val in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(**inputs)

        batch_predictions = [tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=False) for g in
                             outputs]
        predictions.extend(batch_predictions)
        references.extend(batch['target_text'])
        for qid, prediction in zip(qids, batch_predictions):
            predictions_dict[qid] = prediction.replace('<extra_id_0>', '')

            # Ensure removal in dict as well

    metrics = compute_metrics_simple(predictions, references)
    with open(path, "w") as f:
        json.dump(predictions_dict, f)
    return metrics


def train(model, tokenizer, train_dataloader, device, optimizer, scheduler):
    model.train()
    total_loss = 0
    progress_bar = tqdm(train_dataloader, desc="Training", leave=False)

    for batch in progress_bar:
        optimizer.zero_grad()

        question_texts = batch['question']
        context_texts = batch['context']
        target_texts = batch['target_text']

        inputs = tokenizer(context_texts, question_texts, padding=True, truncation=True, max_length=MAX_LENGTH,
                           return_tensors="pt")
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(target_texts, padding=True, truncation=True, max_length=MAX_LENGTH,
                               return_tensors="pt").input_ids

        inputs = {key: val.to(device) for key, val in inputs.items()}
        labels = labels.to(device)
        labels[labels == tokenizer.pad_token_id] = -100

        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        loss.backward()

        total_loss += loss.item()
        optimizer.step()
        scheduler.step()

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(train_dataloader)
    return avg_loss  # Return average loss for printing


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a T5 model on SQuAD 2.0")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--batch_size_train", type=int, default=4, help="Batch size for training")
    parser.add_argument("--batch_size_dev", type=int, default=4, help="Batch size for evaluation")
    parser.add_argument("--path_devset", type=str, required=False, help="Path to the dev set")
    parser.add_argument("--path_trainset", type=str, required=False, help="Path to the train set")
    parser.add_argument("--do_eval", action='store_true', help="Perform evaluation")
    parser.add_argument("--do_train", action='store_true', help="Perform training")
    parser.add_argument("--out_path", type=str, default="cache", help="Output path for saved model and metrics")
    parser.add_argument("--model_name_or_path", type=str, default="google/mt5-base", help="Model name or path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    set_seed(args.seed)  # For reproducibility

    if args.do_train:
        print("Loading model and tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        print("Checking or generating data...")
        train_dataloader = create_data_loader(args.path_trainset, args.batch_size_train)

        optimizer = AdamW(model.parameters(), lr=args.lr)
        total_steps = len(train_dataloader) * args.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

        print("Starting training...")
        for epoch in range(args.epochs):
            print(f"Epoch {epoch + 1}/{args.epochs}")
            avg_loss = train(model, tokenizer, train_dataloader, device, optimizer, scheduler)
            print(f"Epoch {epoch + 1}/{args.epochs} - Average Training Loss: {avg_loss:.4f}")

        print("Training complete. Saving model...")
        model_save_directory = os.path.join(args.out_path, "saved_model")
        os.makedirs(model_save_directory, exist_ok=True)
        model.save_pretrained(model_save_directory)
        tokenizer.save_pretrained(model_save_directory)
        print(f"Model saved to {model_save_directory}")

    if args.do_eval:
        # Load model and tokenizer for evaluation if --do_train is not specified
        if not args.do_train:
            tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
            model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
        create_data_loader(args.path_trainset, args.batch_size_train)
        dev_dataloader = create_data_loader(args.path_devset, batch_size_dev)

        print("Starting evaluation...")
        metrics = evaluate(model, tokenizer, dev_dataloader, device, os.path.join(args.out_path, 'predictions.json'))
        with open(os.path.join(args.out_path, 'metrics.json'), 'w') as file:
            json.dump(metrics, file)

        print(f"Evaluation metrics: {metrics}")


if __name__ == "__main__":
    main()
