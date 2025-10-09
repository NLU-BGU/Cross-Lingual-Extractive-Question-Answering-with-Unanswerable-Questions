
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    pipeline,
    logging,
    AdamW,
    DataCollatorForLanguageModeling,
)
from transformers import GenerationConfig
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from preprocessing.data_processing import load_data, formatting_prompts_func
from preprocessing.evaluating import compute_metrics_simple
import argparse
import json
from tqdm import tqdm
from preprocessing.utils import set_seed, clean_output
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM


class SquadDataset(Dataset):
    def __init__(self, entries, tokenizer, for_training=False):
        self.tokenizer = tokenizer
        self.training = for_training
        self.entries = self._process_data(entries)

    def _process_data(self, entries):
        for entry in entries:
            prompt = (f"### Context: {entry['context'].strip()}\n"
                      f"### Question: {entry['question'].strip()}\n"
                      f"### Answer:")
            completion = f"{entry['answer'].strip()}"  # Remove leading/trailing space
            entry['prompt'] = prompt
            entry['completion'] = completion
        return entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        text = f"{entry['prompt']}{entry['completion']}" if self.training else entry['prompt']

        tokenized = self.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512
        )

        if self.training:
            template_ids = self.tokenizer.encode("### Answer:", add_special_tokens=False)
            input_ids = tokenized["input_ids"][0].tolist()

            start_idx = -1
            for i in range(len(input_ids)):
                if input_ids[i:i + len(template_ids)] == template_ids:
                    start_idx = i
                    break

            if start_idx == -1:
                start_idx = len(input_ids) - 1

            labels = tokenized["input_ids"].clone()
            labels[0, :start_idx + len(template_ids)] = -100
            tokenized["labels"] = labels

        return {k: v.squeeze(0) for k, v in tokenized.items()}

def get_lora_params(model):
    lora_params = [p for n, p in model.named_parameters() if 'lora' in n]
    return lora_params

def prepare_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )

def evaluate(model, tokenizer, dataset, device):
    model.eval()
    predictions = []
    references = []
    results = {}

    with torch.no_grad():
        for i, data in enumerate(tqdm(dataset, desc="Evaluating")):
            input_ids = data["input_ids"].to(device).unsqueeze(0)
            attention_mask = data["attention_mask"].to(device).unsqueeze(0)

            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=50,
                num_return_sequences=1
            )

            pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = clean_output(pred_text.split("### Answer:")[-1].strip())

            predictions.append(answer)
            references.append(dataset.entries[i]["answer"])
            results[dataset.entries[i]["id"]] = answer

    return compute_metrics_simple(predictions, references), results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--path_train_set", type=str, default="")
    parser.add_argument("--path_dev_set", type=str, default="")
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size_train", type=int, default=8)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("*****cuda*****" if torch.cuda.is_available() else "*****cpu*****")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = None
    if args.do_train:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

        peft_config = LoraConfig(
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "up_proj", "o_proj", "k_proj", "down_proj", "gate_proj", "v_proj"],
            r=args.lora_r,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
        model.to(device)
        train_data = load_data(args.path_train_set)
        train_dataset = SquadDataset(train_data[:1000], tokenizer, for_training=True)

        trainer = SFTTrainer(
            model=model,
            train_dataset=train_dataset,
            tokenizer=tokenizer,
            args=TrainingArguments(
                output_dir=args.output_dir,
                num_train_epochs=args.epochs,
                learning_rate=args.lr,
                per_device_train_batch_size=args.batch_size_train,
                save_strategy="no",
                logging_steps=5,
                report_to=[],
                max_steps=-1,
                fp16=True,
                bf16=False,
                lr_scheduler_type="linear",
                do_train=True,
                warmup_ratio=0.1,
            ),
            packing=False,
            dataset_text_field="text",  # Add this line
            max_seq_length=args.max_len , # Add this line
            data_collator = DataCollatorForCompletionOnlyLM(tokenizer= tokenizer, response_template="### Answer:"),
            )

        trainer.train()
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)

    if args.do_eval:
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(args.output_dir, device_map="auto")

        eval_data = load_data(args.path_dev_set)
        eval_dataset = SquadDataset(eval_data, tokenizer, for_training=False)

        metrics, predictions = evaluate(model, tokenizer, eval_dataset, "cuda" if torch.cuda.is_available() else "cpu")

        with open(f"{args.output_dir}/metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)
        with open(f"{args.output_dir}/predictions.json", "w") as f:
            json.dump(predictions, f, indent=4)



if __name__ == "__main__":
    main()