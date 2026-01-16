import os
import torch
import pandas as pd
from PIL import Image
from docx import Document
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification
)

# CONFIG
TEST_DIR = "data/test"
TEST_CSV = "data/test.csv"

# FIELD MAP (MODEL → CSV)
FIELDS = {
    "AGREEMENT_VALUE": "Aggrement Value",
    "START_DATE": "Aggrement Start Date",
    "END_DATE": "Aggrement End Date",
    "RENEWAL_NOTICE": "Renewal Notice (Days)",
    "PARTY_ONE": "Party One",
    "PARTY_TWO": "Party Two",
}

# Resolve real file path
# (CSV base name → actual disk file)
def resolve_file_path(base_name, directory):
    extensions = [
        ".png",
        ".jpg",
        ".jpeg",
        ".docx",
        ".pdf.docx"   # IMPORTANT for test set
    ]

    for ext in extensions:
        candidate = os.path.join(directory, base_name + ext)
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(f"No matching file found for {base_name}")

# Decode BIO predictions
def decode(tokens, labels):
    output = {}
    current_field = None
    buffer = []

    for token, label in zip(tokens, labels):
        if label.startswith("B-"):
            if current_field:
                output[current_field] = " ".join(buffer)
            current_field = label[2:]
            buffer = [token]

        elif label.startswith("I-") and current_field:
            buffer.append(token)

        else:
            if current_field:
                output[current_field] = " ".join(buffer)
                current_field = None
                buffer = []

    if current_field:
        output[current_field] = " ".join(buffer)

    return output

# Load trained models
print("Loading trained models...")

bert_tokenizer = AutoTokenizer.from_pretrained("trained_docx_model")
bert_model = AutoModelForTokenClassification.from_pretrained("trained_docx_model")
bert_model.eval()

layout_processor = LayoutLMv3Processor.from_pretrained(
    "trained_image_model",
    apply_ocr=True
)
layout_model = LayoutLMv3ForTokenClassification.from_pretrained("trained_image_model")
layout_model.eval()

# DOCX prediction
def predict_docx(path):
    doc = Document(path)
    text = " ".join(p.text for p in doc.paragraphs)

    encoding = bert_tokenizer(
        text,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    with torch.no_grad():
        preds = bert_model(**encoding).logits.argmax(-1)[0]

    tokens = bert_tokenizer.convert_ids_to_tokens(
        encoding["input_ids"][0]
    )
    labels = [bert_model.config.id2label[p.item()] for p in preds]

    return decode(tokens, labels)

# IMAGE prediction
def predict_png(path):
    image = Image.open(path).convert("RGB")

    encoding = layout_processor(
        image,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    with torch.no_grad():
        preds = layout_model(**encoding).logits.argmax(-1)[0]

    tokens = layout_processor.tokenizer.convert_ids_to_tokens(
        encoding["input_ids"][0]
    )
    labels = [layout_model.config.id2label[p.item()] for p in preds]

    return decode(tokens, labels)

# Smart routing (DOCX vs IMAGE)
def smart_predict(path):
    # Try DOCX first
    try:
        return predict_docx(path)
    except Exception:
        pass

    # Try image next
    try:
        return predict_png(path)
    except Exception:
        pass

    raise ValueError(f"Unsupported file format: {path}")

# Evaluation: Per-Field Recall
df = pd.read_csv(TEST_CSV)

true_count = {k: 0 for k in FIELDS}
false_count = {k: 0 for k in FIELDS}

print("\nRunning predictions and computing Recall...\n")

for _, row in df.iterrows():
    try:
        file_path = resolve_file_path(row["File Name"], TEST_DIR)
        prediction = smart_predict(file_path)
    except Exception as e:
        print(f"Skipping file {row['File Name']}: {e}")
        continue

    for model_field, csv_field in FIELDS.items():
        gt = str(row[csv_field]).strip()
        pred = prediction.get(model_field, "").strip()

        if gt != "nan" and gt == pred:
            true_count[model_field] += 1
        else:
            false_count[model_field] += 1

# Print Recall
print("Per-Field Recall")
print("----------------")

for field in FIELDS:
    t = true_count[field]
    f = false_count[field]
    recall = t / (t + f) if (t + f) > 0 else 0
    print(f"{field}: {recall:.2f}")
