# IndustryGPT — Specialized Industrial Operations & Manufacturing Assistant

**IndustryGPT** is an industry-specific Large Language Model (LLM) assistant powered by [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and fine-tuned using **4-bit QLoRA**. Designed for industrial operations, manufacturing equipment, and sensor troubleshooting Q&A, the project adapts a general-purpose 7B parameter model into a domain-focused bot within free-tier GPU constraints (single 16 GB Tesla T4) and ships with an interactive **Gradio** chat interface.

---

## Project Objectives
- **Industry Selection:** Focused on industrial operations, manufacturing equipment, and technical sensor troubleshooting.
- **Data Collection:** Gathered domain-specific Q&A data from Hugging Face (`Parssky/industrial-instruction-dataset`, `pana_qa_claude_v1` split) and performed EDA validation before sampling.
- **Model Selection & Training:** Fine-tuned `Qwen/Qwen2.5-7B-Instruct` using **4-bit QLoRA** on a Google Colab **T4 GPU** (`max_steps=120`, well within the 25-epoch feasibility limit).
- **Bot Development:** Built an interactive **Gradio** `ChatInterface` (`share=True`) capable of answering domain-specific technical queries in real time.
- **Demonstration:** Recorded an explanatory walkthrough showcasing the bot handling industrial troubleshooting prompts alongside the base vs. fine-tuned comparison.

---

## Demo Video
> **[Watch the IndustryGPT Walkthrough Video](YOUR_VIDEO_LINK_HERE)** *(Replace with your YouTube / Google Drive / Loom link after recording)*

Suggested demo highlights:
1. Quick overview of the dataset and QLoRA setup.
2. Loss curve convergence (Step 60 → Step 120).
3. Live Gradio Q&A showing the **before vs. after** improvement on a held-out sensor troubleshooting question.

---

## Key Features
- **Parameter-Efficient Fine-Tuning:** 4-bit NormalFloat (NF4) quantization with QLoRA adapters across attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Automated Chat Formatting:** Converts raw industrial Q&A pairs into structured `system` / `user` / `assistant` chat templates using `AutoTokenizer.apply_chat_template`.
- **Reproducible Workflow:** Seeded dataset sampling (`seed=42`), EDA quality validation, training vs. validation loss tracking, and adapter checkpointing.
- **Interactive Demo:** Ready-to-launch **Gradio** `ChatInterface` (`share=True`) for real-time inference.

---

## Dataset & Preprocessing
- **Source:** [`Parssky/industrial-instruction-dataset`](https://huggingface.co/datasets/Parssky/industrial-instruction-dataset) (`pana_qa_claude_v1` split)
- **Raw Scale:** `25,252` rows across `['question', 'answer', 'documents']`
- **Data Quality (EDA):**
  - Empty questions / answers: `0` / `0`
  - Duplicate questions identified: `1,023` (~4.05%)
  - Question word length: min `39`, avg `110.7`, max `276`
  - Answer word length: min `1`, avg `1.4`, max `5` (structured multiple-choice target lists, e.g., `['D']`)
- **Training Subset:** `3,500` shuffled rows split **90/10** (`3,150` train / `350` eval) with sequence packing (`max_length=384`).

---

## Model & Training Configuration

| Parameter | Value |
| :--- | :--- |
| **Base Model** | `Qwen/Qwen2.5-7B-Instruct` |
| **Quantization** | 4-bit NF4, double quantization, `float16` compute |
| **LoRA Config** | `r=16`, `lora_alpha=32`, `lora_dropout=0.05` |
| **Trainer** | TRL `SFTTrainer` (`max_steps=120`, effective batch size `8`) |
| **Optimizer & LR** | `paged_adamw_8bit`, `2e-4`, cosine schedule, `10` warmup steps |
| **Precision & Hardware** | FP16 on single **Tesla T4 GPU** (~25–30 mins) |

---

## Training Results & Evaluation

### Quantitative Metrics
| Step | Training Loss | Validation Loss | Entropy | Mean Token Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **60** | 0.7545 | 0.7445 | 0.7693 | 80.85% |
| **120** | **0.7015** | **0.6488** | 0.6353 | **82.75%** |

*Training loss dropped sharply from ~2.60 to ~1.00 within the first 30 steps and converged smoothly. Validation loss remained slightly below training loss at Step 120, indicating strong generalization without overfitting.*

### Qualitative Comparison (Held-Out Prompt)
On a series-connected sensor troubleshooting question (*identifying which option is NOT a valid cause of a blinking error indicator*):
- **Base Model (Before Fine-Tuning):** `{"answer": ["B"]}` ❌
- **IndustryGPT (After Fine-Tuning):** `['D']` ✅ *(matches ground truth)*

---

## Repository Contents
- `industry-gpt (4).ipynb` — Full end-to-end notebook covering library setup, EDA, QLoRA fine-tuning, evaluation, loss curve plotting, adapter export, and Gradio deployment.
- `industrygpt_final_adapter/` *(generated)* — Saved LoRA adapter weights and tokenizer config (`adapter_model.safetensors`, `adapter_config.json`, `tokenizer.json`, etc.).

---

## How to Run

### 1. Install Dependencies
```bash
pip uninstall -y torchvision
pip install -q -U trl peft "bitsandbytes>=0.46.1" accelerate transformers gradio matplotlib
