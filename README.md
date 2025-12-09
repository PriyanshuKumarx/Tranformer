# Dream 7B Diffusion LLM – Beginner-Friendly Inference Setup (4GB GPU Friendly)

This project demonstrates how to run the **Dream 7B Diffusion Large Language Model (dLLM)** on a low‑VRAM GPU such as the **RTX 3050 (4GB)** using:

- 4‑bit quantization  
- HuggingFace Transformers  
- Accelerate device mapping  
- Custom Dream diffusion generation  

The goal of this project is **learning**, not performance — you will generate simple, small text outputs while understanding how diffusion-based LLMs work internally.

---

## 🚀 Features

- Load Dream 7B in **4‑bit** so it fits in 4GB VRAM  
- Run Dream’s **diffusion_generate()** sampling  
- Simple minimal inference script  
- Theory documentation included  
- Windows-friendly setup  

---

## 📦 Installation

### 1. Create a virtual environment

```bash
conda create -n dream python=3.10 -y
conda activate dream
```

### 2. Install PyTorch (CUDA 11.8 for RTX 3050)

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install dependencies

```bash
pip install transformers==4.46.2 bitsandbytes accelerate sentencepiece
```

---

## 🧠 Minimal Dream 7B Inference Script

```python
import torch
from transformers import AutoTokenizer, AutoModel

model_name = "Dream-org/Dream-v0-Instruct-7B"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)

print("Loading 4-bit quantized model...")
model = AutoModel.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
    dtype=torch.bfloat16,
    trust_remote_code=True
)

model.eval()

messages = [
    {"role": "user", "content": "Say one short sentence about AI in simple words."}
]

inputs = tokenizer.apply_chat_template(
    messages,
    return_tensors="pt",
    return_dict=True,
    add_generation_prompt=True
)

device = list(model.parameters())[0].device
input_ids = inputs["input_ids"].to(device)
attention_mask = inputs["attention_mask"].to(device)

output = model.diffusion_generate(
    input_ids,
    attention_mask=attention_mask,
    max_new_tokens=32,
    steps=32,
    temperature=0.3,
    top_p=0.9,
    return_dict_in_generate=True
)

generated_ids = output.sequences[0]
text = tokenizer.decode(generated_ids, skip_special_tokens=True)

print("\n===== OUTPUT =====")
print(text)
```

---

## 📘 Understanding the Internals

This project uses:

### ✔ **Transformers**
Self-attention layers that process tokens and context.

### ✔ **Tokenizers**
Convert text ↔ token IDs using Dream’s custom BPE vocabulary.

### ✔ **Diffusion LLM Sampling**
Dream does NOT generate text left‑to‑right.  
Instead, it:

1. Starts with a masked noisy sequence  
2. Predicts full token distributions  
3. Computes token confidence (entropy / margin)  
4. Regenerates low-confidence tokens  
5. Repeats for 32–64 denoising steps  
6. Produces refined, coherent output  

### ✔ **Quantization (4‑bit)**
Allows Dream 7B to load inside a 4GB GPU.

### ✔ **Accelerate Device Mapping**
Splits the model across GPU + CPU automatically.

---

## ⚠️ Notes for Low VRAM (RTX 3050 4GB)

Use:
- `load_in_4bit=True`
- `max_new_tokens <= 32`
- `steps <= 32`

Large settings will cause CUDA OOM errors.

---

## 🗂 Folder Structure

```
/Dream-7B-Inference
│── transformer.py    # Main inference script
│── README.md         # Documentation (this file)
│── requirements.txt  # Python dependencies
```

---

## 📎 Citation

If you use Dream checkpoints:

```
@article{ye2025dream,
  title={Dream 7B: Diffusion Large Language Models},
  author={Ye, Jiacheng and Xie, Zhihui and Zheng, Lin and Gao, Jiahui and Wu, Zirui and Jiang, Xin and Li, Zhenguo and Kong, Lingpeng},
  journal={arXiv preprint arXiv:2508.15487},
  year={2025}
}
```

---

## 💬 Support

If you want:

- a Gradio UI  
- a cleaner inference wrapper  
- visualization of diffusion steps  
- a simplified theory PDF  

Ask anytime — I can build it for you.
