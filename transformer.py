import torch
from transformers import AutoTokenizer, AutoModel

model_name = "Dream-org/Dream-v0-Instruct-7B"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True
)

# Check if GPU is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

print("Loading model...")
model = AutoModel.from_pretrained(
    model_name,
    device_map="auto",          # Let accelerate handle device placement
    dtype=torch.float16,       # Use 16-bit precision to save memory
    trust_remote_code=True,
    low_cpu_mem_usage=True,
)

model.eval()

print("Running a tiny test...")

messages = [
    {"role": "user", "content": "Say one short sentence about AI in simple words."}
]

inputs = tokenizer.apply_chat_template(
    messages,
    return_tensors="pt",
    return_dict=True,
    add_generation_prompt=True
)

# Move inputs to the correct device
# Since model is already on devices via device_map, we need to check where input_ids are
if hasattr(model, 'device'):
    device = model.device
elif hasattr(model, 'hf_device_map'):
    # Find the first device in the device map
    device = next(iter(model.hf_device_map.values()))
    if isinstance(device, int):
        device = f"cuda:{device}"
else:
    device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Model is on: {device}")

# Move inputs to the same device
inputs = {k: v.to(device) for k, v in inputs.items()}

# Generate with lower memory settings for 4GB GPU
output = model.diffusion_generate(
    inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    max_new_tokens=32,
    steps=32,
    temperature=0.3,
    top_p=0.9,
    return_dict_in_generate=True,
)

generated_ids = output.sequences[0]
text = tokenizer.decode(generated_ids, skip_special_tokens=True)

print("\n==================== OUTPUT ====================")
print(text)

# Clear GPU cache
if torch.cuda.is_available():
    torch.cuda.empty_cache()