# Cross-Lingual Extractive Question Answering with Unanswerable Questions

Official implementation of the paper published at *SEM 2025, introducing an enhanced Generalized Cross-Lingual Transfer (G-XLT) task that explicitly handles unanswerable questions in cross-lingual contexts.

## Authors

- **Yuval Gorodissky** - Ben-Gurion University of the Negev (yuvalgor@post.bgu.ac.il)
- **Elior Sulem** - Ben-Gurion University of the Negev (eliorsu@bgu.ac.il)
- **Dan Roth** - University of Pennsylvania & Oracle AI (danroth@seas.upenn.edu)

**Affiliations**:
- Faculty of Computer and Information Science, Institute for Applied AI Research, Ben-Gurion University of the Negev
- Data Science Research Center, Ben-Gurion University of the Negev
- Department of Computer and Information Science, University of Pennsylvania
- Oracle AI

## Abstract

Cross-lingual Extractive Question Answering (EQA) extends standard EQA by requiring models to find answers in passages written in different languages from the questions. The Generalized Cross-Lingual Transfer (G-XLT) task evaluates models' zero-shot ability to transfer question answering capabilities across languages using only English training data.

While previous research has primarily focused on scenarios where answers are always present, real-world applications often encounter situations where no answer exists within the given context. This paper introduces an enhanced G-XLT task definition that explicitly handles unanswerable questions, bridging a critical gap in current research.

## Key Contributions

- **Enhanced G-XLT Task Definition**: Extends the Generalized Cross-Lingual Transfer task to explicitly handle unanswerable questions
- **New Datasets**:
  - **miXQuAD**: Covers 12 language pairs with both answerable and unanswerable questions
  - **MLQA-IDK**: Covers 7 language pairs with explicit "I Don't Know" responses
- **Comprehensive Evaluation**: Evaluates state-of-the-art LLMs using:
  - Fine-tuning approaches
  - Parameter-efficient techniques (LoRA)
  - In-context learning methods
- **Trade-off Analysis**: Reveals interesting trade-offs between smaller fine-tuned models' performance on answerable questions versus larger in-context learning models' capability on unanswerable questions
- **Language Similarity Analysis**: Examines language similarity patterns based on model performance, finding alignments with known language families

## Project Structure
```
Cross-Lingual-Extractive-Question-Answering-with-Unanswerable-Questions/
├── datasets/
│   ├── MiXQuAD/
│   ├── MLQA-IDK/
│   ├── repliQA-Trans/
│   └── xtreme-up/
├── src/
│   ├── preprocessing/
│   │   ├── data_processing.py
│   │   ├── evaluating.py
│   │   └── utils.py
│   ├── prompts/
│   │   ├── squad.json
│   │   └── utils.py
│   ├── in_context_learning_model.py
│   ├── in_context_learning_gpt_4.py
│   ├── mT5.py
│   ├── LoRa_FT_T5.py
│   ├── decoder.py
│   └── run_squad.py
├── requirements.txt
├── .gitignore
└── README.md
```
## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended: 40GB+ GPU memory for large models)
- Hugging Face account (for gated models)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd Cross-Lingual-Extractive-Question-Answering-with-Unanswerable-Questions
```

2. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
```bash
# Create .env file for API keys
echo "HF_TOKEN=your_huggingface_token" > .env
echo "OPENAI_API_KEY=your_openai_key" >> .env  # If using GPT-4 experiments
```

## Datasets

### miXQuAD
Our miXQuAD dataset covers **12 language pairs** with both answerable and unanswerable questions. The dataset follows the SQuAD 2.0 format and includes:
- Native and translated versions
- Language pairs covering high-resource and low-resource languages
- Balanced distribution of answerable and unanswerable questions

**Format**: `{passage_language}_{question_language}-v2.0.json`

**Example**: `en_es-v2.0.json` (English passages, Spanish questions)

### MLQA-IDK
The MLQA-IDK dataset extends MLQA with explicit handling of unanswerable questions, covering **7 language pairs**.

**Format**: `augmented_test-context-{lang1}-question-{lang2}.json`

### Additional Datasets
- **repliQA-Trans**: Translated repliQA for additional language coverage
- **XTREME-UP**: Extended to 27 languages including low-resource languages

### Supported Languages
**High-resource**: English (en), Spanish (es), German (de), Arabic (ar), Chinese (zh), Hindi (hi), Vietnamese (vi), Russian (ru), Turkish (tr), Romanian (ro), Greek (el), Thai (th), Finnish (fi), Japanese (ja), Korean (ko)

**Low-resource**: Bengali (bn), Telugu (te), Tamil (ta), Urdu (ur), Gujarati (gu), Kannada (kn), Malayalam (ml), Marathi (mr), Punjabi (pa), Odia (or), Assamese (as), and more

## Usage

### 1. In-Context Learning with Uncertainty Quantification

Evaluate large language models using in-context learning with multiple prompt variants and uncertainty estimation:

```bash
python src/in_context_learning_model.py \
  --model_name google/flan-t5-xl \
  --data_file datasets/MiXQuAD/en_es-v2.0.json \
  --output_dir outputs/icl_flan_t5_en_es \
  --batch_size 4 \
  --p_variant variant1 \
  --max_length 50 \
  --k_beams 1 \
  --binary_answerability_prompt \
  --demo_variant 1 \
  --language1 en \
  --language2 es \
  --uncertainty_method ClaimConditionedProbability
```

**Key Parameters**:
- `--p_variant`: Prompt hint variant (variant1: "unanswerable", variant2: "IDK", variant3: "N/A")
- `--binary_answerability_prompt`: Enable explicit answerability classification
- `--demo_variant`: Few-shot demonstration set selection (1/2/3)
- `--language1/language2`: Passage and question languages
- `--uncertainty_method`: Uncertainty quantification method

### 2. Fine-Tuning mT5

Full fine-tuning approach for multilingual T5 models:

```bash
python src/mT5.py \
  --model_name_or_path google/mt5-base \
  --path_trainset datasets/MiXQuAD/en_en-v2.0.json \
  --path_devset datasets/MiXQuAD/en_es-v2.0.json \
  --out_path outputs/mt5_en_es \
  --do_train \
  --do_eval \
  --epochs 3 \
  --lr 5e-5 \
  --batch_size_train 4 \
  --batch_size_dev 8 \
  --seed 42
```

### 3. Parameter-Efficient Fine-Tuning (LoRA)

Memory-efficient fine-tuning using Low-Rank Adaptation:

```bash
python src/LoRa_FT_T5.py \
  --model_name_or_path google/flan-t5-xl \
  --train_data_path datasets/MiXQuAD/en_en-v2.0.json \
  --val_data_path datasets/MiXQuAD/en_es-v2.0.json \
  --output_dir outputs/lora_t5_en_es \
  --do_train \
  --do_eval \
  --num_train_epochs 3 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --learning_rate 5e-5 \
  --lora_r 64 \
  --lora_alpha 32 \
  --lora_dropout 0.1 \
  --uncertainty_method ClaimConditionedProbability
```

**Note**: Set `HF_TOKEN` environment variable for accessing gated models.

### 4. GPT-4 Evaluation

Evaluate GPT-4's performance on the enhanced G-XLT task:

```bash
python src/in_context_learning_gpt_4.py \
  --data_file datasets/MiXQuAD/en_es-v2.0.json \
  --output_dir outputs/gpt4_en_es \
  --p_variant variant1 \
  --max_length 50 \
  --demo_variant 1 \
  --language1 en \
  --language2 es \
  --binary_answerability_prompt
```

**Note**: Requires `OPENAI_API_KEY` in environment or `.env` file.

### 5. BERT-style Encoder Models

Train encoder-based models for extractive QA:

```bash
python src/run_squad.py \
  --model_type bert \
  --model_name_or_path bert-base-multilingual-cased \
  --data_dir datasets/MiXQuAD/ \
  --train_file en_en-v2.0.json \
  --predict_file en_es-v2.0.json \
  --output_dir outputs/mbert_en_es \
  --do_train \
  --do_eval \
  --version_2_with_negative \
  --per_gpu_train_batch_size 8 \
  --learning_rate 3e-5 \
  --num_train_epochs 3 \
  --max_seq_length 384 \
  --doc_stride 128
```

## Prompt Strategies

The framework implements three prompt hint variants for handling unanswerable questions:

- **Variant 1**: "If it cannot be answered based on the passage, reply 'unanswerable'"
- **Variant 2**: "If you don't know the answer, reply 'IDK'"
- **Variant 3**: "If there is no correct answer, reply 'N/A'"

Additionally, we support:
- **Regular Prompt**: Basic QA without explicit unanswerable hints
- **Hint-Translate Prompt**: Includes language translation instructions
- **Chain-of-Thought (CoT)**: Step-by-step reasoning before answering

## Uncertainty Quantification

The framework integrates **lm-polygraph** for uncertainty estimation, supporting 25+ methods including:

- **ClaimConditionedProbability**: Confidence based on claim probability
- **SemanticEntropy**: Uncertainty based on semantic clustering
- **MaximumSequenceProbability**: Maximum probability across sequences
- **PTrue**: Probability of truthfulness
- And many more (see `src/preprocessing/utils.py`)

Uncertainty scores are saved alongside predictions for calibration and selective prediction analysis.

## Evaluation Metrics

### Extractive QA Metrics
- **F1 Score**: Token-level overlap between prediction and gold answer
- **Exact Match (EM)**: Binary exact match between prediction and gold answer
- **Has-Answer F1/EM**: Metrics for answerable questions only
- **No-Answer F1/EM**: Metrics for unanswerable questions only

### Answerability Classification Metrics
- **Accuracy**: Overall classification accuracy
- **F1 Score**: Separate for answerable and unanswerable classes
- **Precision/Recall**: For both answerable and unanswerable classes
- **Confusion Matrix**: True Positives, True Negatives, False Positives, False Negatives

### Confidence Metrics
- Average confidence (all instances)
- Average confidence (answerable instances)
- Average confidence (unanswerable instances)

## Experimental Findings

Our experiments reveal several key insights:

1. **Model Trade-offs**:
   - Smaller fine-tuned models excel at answerable questions
   - Larger in-context learning models better handle unanswerable questions
   - Parameter-efficient methods (LoRA) offer competitive performance with reduced memory

2. **Language Transfer Patterns**:
   - Models show performance patterns aligning with linguistic families
   - Language similarity impacts transfer learning effectiveness
   - Cross-lingual transfer degrades more significantly for unanswerable questions

3. **Prompt Engineering Impact**:
   - Explicit hint variants significantly improve unanswerable question detection
   - Few-shot demonstrations improve cross-lingual transfer
   - Chain-of-thought reasoning helps but increases latency

## Output Format

All evaluation scripts produce:
- `predictions_{prompt_type}.json`: Model predictions indexed by question ID
- `confidence_{prompt_type}.json`: Uncertainty scores per prediction (when applicable)
- `metrics.json`: Comprehensive evaluation metrics
- Model checkpoints: Saved in output directory (for training scripts)

**Example metrics.json**:
```json
{
  "Regular-Prompt": {
    "average_f1": 67.5,
    "average_exact_match": 55.2,
    "f1_has_ans": 78.3,
    "exact_match_has_ans": 68.1,
    "f1_no_ans": 56.7,
    "exact_match_no_ans": 42.3
  },
  "Answerability": {
    "accuracy": 72.4,
    "f1_score_answerable": 75.8,
    "f1_score_unanswerable": 69.0
  }
}
```

## Best Practices

### Memory Management
- Use batch size 1-4 for models >10B parameters
- Enable 4-bit/8-bit quantization for large models
- Use LoRA instead of full fine-tuning when GPU memory is limited
- Leverage gradient checkpointing during training

### Cross-Lingual Transfer
- Start with multilingual pretrained models (mT5, mBERT, XLM-RoBERTa)
- Use English training data for zero-shot transfer
- Experiment with translate-train vs translate-test strategies
- Monitor performance separately for answerable vs unanswerable questions

### Uncertainty Estimation
- ClaimConditionedProbability and SemanticEntropy work well for QA
- Use confidence thresholds for selective prediction
- Calibrate confidence scores on validation sets
- Consider computational cost vs accuracy trade-offs

## Troubleshooting

**CUDA Out of Memory**:
- Reduce batch size or enable gradient accumulation
- Use model quantization (4-bit/8-bit via bitsandbytes)
- Switch to LoRA instead of full fine-tuning
- Use gradient checkpointing

**Hugging Face Authentication Error**:
```bash
export HF_TOKEN=your_token
# Or login via CLI
huggingface-cli login
```

**OpenAI API Rate Limits**:
- Add delays between requests (implemented in GPT-4 script)
- Use batch processing where possible
- Monitor API usage and quotas

## Citation

If you use this code or datasets in your research, please cite our paper published at *SEM 2025:
```bibtex
@inproceedings{gorodissky2025crosslingual,
  title={Cross-Lingual Extractive Question Answering with Unanswerable Questions},
  author={Gorodissky, Yuval and Sulem, Elior and Roth, Dan},
  booktitle={Proceedings of the 14th Joint Conference on Lexical and Computational Semantics (*SEM 2025)},
  year={2025}
}
```
## License

[Add your license here - MIT, Apache 2.0, etc.]

## Acknowledgments

This work builds upon:
- Hugging Face Transformers library
- lm-polygraph for uncertainty estimation
- SQuAD 2.0, MLQA, and XTREME benchmarks
- The broader cross-lingual NLP research community

## Contact

For questions, issues, or collaborations:
- Open an issue on GitHub
- Email: [yuvalgor@post.bgu.ac.il](mailto):

---

**Note**: This is research code. For production use, additional optimization and error handling may be required.
