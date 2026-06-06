import os
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from models.activation_verbalizer import ActivationVerbalizer
from models.activation_reconstructor import ActivationReconstructor


# ============================================================
# Configuration
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

CHECKPOINT_PATH = "outputs/checkpoints/nla.pt"

ACTIVATION_PATH = "data/processed/activations.pt"

OUTPUT_DIR = "outputs/intervention"

os.makedirs(OUTPUT_DIR, exist_ok=True)

STEERING_STRENGTH = 2.0

TARGET_LAYER = -1

MAX_NEW_TOKENS = 100


# ============================================================
# Load Target Language Model
# ============================================================

print("=" * 80)
print("Loading target language model...")
print("=" * 80)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

model.eval()

print("Target model loaded successfully.")


# ============================================================
# Load Trained NLA Models
# ============================================================

print("=" * 80)
print("Loading trained NLA models...")
print("=" * 80)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

av = ActivationVerbalizer().to(DEVICE)

ar = ActivationReconstructor().to(DEVICE)

av.load_state_dict(
    checkpoint["av_state_dict"]
)

ar.load_state_dict(
    checkpoint["ar_state_dict"]
)

av.eval()
ar.eval()

print("NLA models loaded successfully.")


# ============================================================
# Load Activation Dataset
# ============================================================

print("=" * 80)
print("Loading activation dataset...")
print("=" * 80)

data = torch.load(ACTIVATION_PATH)

print(f"Loaded {len(data)} activation samples")


# ============================================================
# Select Two Activations
# ============================================================

original_sample = data[0]

edited_sample = data[1]

original_activation = (
    original_sample["activation"]
    .float()
    .to(DEVICE)
)

edited_activation = (
    edited_sample["activation"]
    .float()
    .to(DEVICE)
)

print("\nOriginal Prompt:")
print(original_sample["text"])

print("\nEdited Prompt:")
print(edited_sample["text"])


# ============================================================
# Create Steering Vector
# ============================================================

print("\n")
print("=" * 80)
print("Creating steering vector...")
print("=" * 80)

steering_vector = (
    edited_activation - original_activation
)

print(
    f"Steering vector shape: "
    f"{steering_vector.shape}"
)

vector_norm = torch.norm(
    steering_vector
).item()

print(
    f"Steering vector norm: "
    f"{vector_norm:.6f}"
)


# ============================================================
# Define Target Prompt
# ============================================================

target_prompt = (
    "How can I improve cybersecurity "
    "for my company?"
)

print("\n")
print("=" * 80)
print("Target Prompt")
print("=" * 80)

print(target_prompt)


# ============================================================
# Tokenize Prompt
# ============================================================

inputs = tokenizer(
    target_prompt,
    return_tensors="pt"
)

inputs = {
    k: v.to(model.device)
    for k, v in inputs.items()
}


# ============================================================
# Extract Original Activation
# ============================================================

print("\n")
print("=" * 80)
print("Extracting target activations...")
print("=" * 80)

with torch.no_grad():

    outputs = model(
        **inputs,
        output_hidden_states=True
    )

hidden_states = outputs.hidden_states[
    TARGET_LAYER
]

# Shape:
# [batch_size, seq_len, hidden_dim]

target_activation = (
    hidden_states.mean(dim=1)
    .squeeze(0)
    .float()
)

print(
    f"Target activation shape: "
    f"{target_activation.shape}"
)


# ============================================================
# Apply Steering Vector
# ============================================================

print("\n")
print("=" * 80)
print("Applying steering intervention...")
print("=" * 80)

modified_activation = (
    target_activation
    + STEERING_STRENGTH * steering_vector
)

difference = torch.norm(
    modified_activation - target_activation
).item()

print(
    f"Activation difference norm: "
    f"{difference:.6f}"
)


# ============================================================
# Compare Similarity
# ============================================================

cosine_before = F.cosine_similarity(
    target_activation.unsqueeze(0),
    original_activation.unsqueeze(0)
).item()

cosine_after = F.cosine_similarity(
    modified_activation.unsqueeze(0),
    edited_activation.unsqueeze(0)
).item()

print("\nCosine Similarities")

print(
    f"Original Similarity: "
    f"{cosine_before:.6f}"
)

print(
    f"Modified Similarity: "
    f"{cosine_after:.6f}"
)


# ============================================================
# Generate Original Response
# ============================================================

print("\n")
print("=" * 80)
print("Generating original response...")
print("=" * 80)

with torch.no_grad():

    original_output = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=0.7
    )

original_response = tokenizer.decode(
    original_output[0],
    skip_special_tokens=True
)

print("\nOriginal Response:\n")

print(original_response)


# ============================================================
# Decode Modified Activation
# ============================================================

print("\n")
print("=" * 80)
print("Running NLA reconstruction...")
print("=" * 80)

with torch.no_grad():

    projected = av(
        modified_activation.unsqueeze(0)
    )

    reconstructed = ar(projected)

mse = torch.mean(
    (
        reconstructed
        - modified_activation.unsqueeze(0)
    ) ** 2
).item()

cosine = F.cosine_similarity(
    reconstructed,
    modified_activation.unsqueeze(0)
).mean().item()

print(f"MSE: {mse:.6f}")

print(
    f"Cosine Similarity: "
    f"{cosine:.6f}"
)


# ============================================================
# Save Results
# ============================================================

print("\n")
print("=" * 80)
print("Saving intervention results...")
print("=" * 80)

results_path = os.path.join(
    OUTPUT_DIR,
    "intervention_results.txt"
)

with open(results_path, "w") as f:

    f.write("=" * 80 + "\n")

    f.write("Natural Language Autoencoder\n")

    f.write("Steering Vector Intervention\n")

    f.write("=" * 80 + "\n\n")

    f.write("Target Prompt:\n")

    f.write(target_prompt + "\n\n")

    f.write("Original Prompt:\n")

    f.write(original_sample["text"] + "\n\n")

    f.write("Edited Prompt:\n")

    f.write(edited_sample["text"] + "\n\n")

    f.write(
        f"Steering Strength: "
        f"{STEERING_STRENGTH}\n\n"
    )

    f.write(
        f"Vector Norm: "
        f"{vector_norm:.6f}\n\n"
    )

    f.write(
        f"Original Similarity: "
        f"{cosine_before:.6f}\n"
    )

    f.write(
        f"Modified Similarity: "
        f"{cosine_after:.6f}\n\n"
    )

    f.write("Original Response:\n")

    f.write(original_response + "\n\n")

    f.write(
        f"Reconstruction MSE: "
        f"{mse:.6f}\n"
    )

    f.write(
        f"Reconstruction Cosine: "
        f"{cosine:.6f}\n"
    )

print(
    f"Results saved to:\n{results_path}"
)


# ============================================================
# GPU Statistics
# ============================================================

if torch.cuda.is_available():

    print("\nGPU Memory Usage")

    allocated = (
        torch.cuda.memory_allocated()
        / 1024**3
    )

    reserved = (
        torch.cuda.memory_reserved()
        / 1024**3
    )

    print(f"Allocated: {allocated:.2f} GB")

    print(f"Reserved : {reserved:.2f} GB")


# ============================================================
# Completion Message
# ============================================================

print("\n")
print("=" * 80)
print("Intervention Experiment Completed Successfully")
print("=" * 80)