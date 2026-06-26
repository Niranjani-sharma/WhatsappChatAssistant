# Personalized LLM Trained on WhatsApp Chats

**Author: Niranjani Sharma**

A transformer-based language model trained end-to-end on personal WhatsApp chat data to emulate individual conversational style — built entirely from scratch without relying on pre-trained weights.

---

## Project Overview

This project builds a custom Large Language Model that mimics a person's texting style by training on ~51k tokens extracted from real WhatsApp conversations. The entire pipeline — from raw chat parsing to fine-tuned inference — is implemented from scratch, covering BPE tokenization, transformer architecture, instruction tuning, and LoRA fine-tuning.

---

## Tech Stack

- **Python**, **PyTorch**
- **Custom BPE Tokenizer** (minbpe — implemented from scratch)
- **Custom GPT-style Transformer** (implemented from scratch)
- **LoRA** (Low-Rank Adaptation for parameter-efficient fine-tuning)
- **LangChain** (conversation memory and context management)
- **Streamlit** (interactive web demo)
- **Jupyter Notebooks** (full reproducible pipeline)

---

## Repository Structure

```
WhatsApp-Chat-Assistant/
├── app.py                        # Streamlit chat interface
├── requirements.txt
├── minbpe/                       # Custom BPE tokenizer (from scratch)
│   ├── base.py
│   ├── basic.py
│   ├── regex.py
│   └── gpt4.py
├── transformer/
│   └── model.py                  # GPT-style transformer (from scratch)
├── tokenizer/
│   ├── my_tokenizer.model        # Trained tokenizer
│   └── my_tokenizer.vocab        # Vocabulary (1024 tokens)
└── notebooks/
    ├── 1_DataCleaning.ipynb
    ├── 2_BytePairEncoding.ipynb
    ├── 3_TransformerModel.ipynb
    ├── 4_1_ModelTrainingAllBatches.ipynb
    ├── 4_2_ModelTrainingRandomBatches.ipynb
    ├── 5_FineTuningDataset.ipynb
    ├── 6_1_FineTuningNoContext.ipynb
    └── 6_2_FineTuningWithContext.ipynb
```

---

## Pipeline

### 1. Data Cleaning (`1_DataCleaning.ipynb`)
- Parsed raw WhatsApp `.txt` export into a structured pandas DataFrame
- Removed media messages, deleted messages, URLs, emails, group notifications, and @-tags
- Normalized text for training consistency

### 2. BPE Tokenization (`2_BytePairEncoding.ipynb`)
- Trained a custom Byte Pair Encoding tokenizer (1024 merges) on the cleaned chat corpus
- Added special tokens: `<|startoftext|>`, `<|endoftext|>`, `<|separator|>`, `<|padding|>`, `<|unk|>`
- Saved tokenizer model and vocabulary for reuse

### 3. Transformer Architecture (`3_TransformerModel.ipynb`)
- Built a GPT-style decoder-only transformer from scratch in PyTorch
- Architecture: 4 layers, 8 attention heads, 512 embedding dimensions, 512 block size
- Includes multi-head self-attention, feed-forward layers, and layer normalization

### 4. Pre-Training (`4_1`, `4_2` notebooks)
- Pre-trained on the raw chat corpus using next-token prediction
- Experimented with sequential (all batches) vs. random batch sampling strategies

### 5. Instruction Dataset Creation (`5_FineTuningDataset.ipynb`)
- Converted raw dialogues into instruction-following format:  
  `<|startoftext|>{prompt}<|separator|>{response}<|endoftext|>`
- Built a curated dataset pairing user prompts with model responses

### 6. Fine-Tuning with LoRA (`6_1`, `6_2` notebooks)
- Applied LoRA to reduce trainable parameters while maintaining personalization quality
- Experimented with two approaches:
  - **No context**: single-turn instruction fine-tuning
  - **With context**: multi-turn dialogue with conversation history

---

## Key Results

| Stage | Outcome |
|---|---|
| Tokenizer | 1024-token vocabulary trained on chat-specific text patterns |
| Pre-training | Model learns chat-like structure and informal language patterns |
| Fine-tuning | Model responds in first-person, informal style matching source data |
| LoRA | Reduced fine-tuning compute by limiting updates to low-rank weight matrices |

---

## Running the Demo

> **Note:** Model checkpoint (`.pth`) and training data are excluded from the repo (see `.gitignore`). You must train your own checkpoint to run the demo.

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Future Improvements

- Evaluate response quality with BLEU/ROUGE metrics
- Deploy as a real-time inference API (FastAPI)
- Scale dataset and model size for improved fluency

---

## Privacy & Ethics

All training data comes from personal WhatsApp conversations. Raw chat data is not distributed and is excluded from this repository. The model is trained solely for educational and research purposes.

---

## License

This project is for educational and personal research use only.
