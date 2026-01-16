import os
import shutil
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from docx import Document
from PIL import Image
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification
)

# APP INIT
app = FastAPI(
    title="Rental Agreement Metadata Extraction API",
    description="Extracts metadata from DOCX and scanned documents using ML models",
    version="1.0"
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# FIELD MAP
FIELDS = [
    "AGREEMENT_VALUE",
    "START_DATE",
    "END_DATE",
    "RENEWAL_NOTICE",
    "PARTY_ONE",
    "PARTY_TWO",
]

# Decode BIO labels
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

# LOAD MODELS (ONCE)
print("Loading models...")

bert_tokenizer = AutoTokenizer.from_pretrained("trained_docx_model")
bert_model = AutoModelForTokenClassification.from_pretrained("trained_docx_model")
bert_model.eval()

layout_processor = LayoutLMv3Processor.from_pretrained(
    "trained_image_model",
    apply_ocr=True
)
layout_model = LayoutLMv3ForTokenClassification.from_pretrained("trained_image_model")
layout_model.eval()

# DOCX INFERENCE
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

# IMAGE INFERENCE
def predict_image(path):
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

# API ENDPOINT
@app.post("/extract")
async def extract_metadata(file: UploadFile = File(...)):
    filename = file.filename.lower()
    save_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        if filename.endswith(".docx"):
            prediction = predict_docx(save_path)

        elif filename.endswith((".png", ".jpg", ".jpeg")):
            prediction = predict_image(save_path)

        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Upload DOCX or image."
            )

        # Ensure all fields exist in output
        response = {field: prediction.get(field, "") for field in FIELDS}
        return response

    finally:
        if os.path.exists(save_path):
            os.remove(save_path)

# ROOT
@app.get("/")
def health_check():
    return {"status": "API is running"}
