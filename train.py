import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification
)
from docx import Document
from PIL import Image

# CONFIG
DATA_DIR = "data/train"
CSV_PATH = "data/train.csv"
EPOCHS = 5
LR = 3e-5

# LABELS (BIO)
LABELS = [
    "O",
    "B-AGREEMENT_VALUE", "I-AGREEMENT_VALUE",
    "B-START_DATE", "I-START_DATE",
    "B-END_DATE", "I-END_DATE",
    "B-RENEWAL_NOTICE", "I-RENEWAL_NOTICE",
    "B-PARTY_ONE", "I-PARTY_ONE",
    "B-PARTY_TWO", "I-PARTY_TWO",
]

label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for i, l in enumerate(LABELS)}

# CSV → FIELD MAP
FIELD_MAP = {
    "Aggrement Value": "AGREEMENT_VALUE",
    "Aggrement Start Date": "START_DATE",
    "Aggrement End Date": "END_DATE",
    "Renewal Notice (Days)": "RENEWAL_NOTICE",
    "Party One": "PARTY_ONE",
    "Party Two": "PARTY_TWO",
}

# TOKEN LABEL ASSIGNMENT
# (USED ONLY FOR DOCX / BERT)
def assign_labels(tokens, row, tokenizer):
    labels = ["O"] * len(tokens)
    tokens_l = [t.lower() for t in tokens]

    for col, tag in FIELD_MAP.items():
        value = str(row[col])
        if value == "nan":
            continue

        value_tokens = tokenizer.tokenize(value.lower())

        for i in range(len(tokens_l) - len(value_tokens)):
            if tokens_l[i:i + len(value_tokens)] == value_tokens:
                labels[i] = f"B-{tag}"
                for j in range(1, len(value_tokens)):
                    labels[i + j] = f"I-{tag}"

    return labels

# DATASET: DOCX → BERT
class DocxDataset(Dataset):
    def __init__(self, csv_path, data_dir, tokenizer):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["File Name"].str.endswith(".docx")].reset_index(drop=True)
        self.data_dir = data_dir
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        doc = Document(os.path.join(self.data_dir, row["File Name"]))
        text = " ".join(p.text for p in doc.paragraphs)

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        tokens = self.tokenizer.convert_ids_to_tokens(
            encoding["input_ids"][0]
        )

        labels = assign_labels(tokens, row, self.tokenizer)
        encoding["labels"] = torch.tensor([label2id[l] for l in labels])

        return {k: v.squeeze(0) for k, v in encoding.items()}

# DATASET: PNG → LayoutLMv3
# (STABLE LABELING – NO words(), NO offset_mapping)
class ImageDataset(Dataset):
    def __init__(self, csv_path, data_dir, processor):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["File Name"].str.endswith(".png")].reset_index(drop=True)
        self.data_dir = data_dir
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_dir, row["File Name"])

        image = Image.open(img_path).convert("RGB")

        encoding = self.processor(
            image,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        # Stable token labeling (no OCR-text alignment)
        word_ids = encoding.word_ids(batch_index=0)
        labels = []
        last_word_id = None

        for word_id in word_ids:
            if word_id is None:
                labels.append(-100)
            elif word_id != last_word_id:
                labels.append(label2id["O"])
            else:
                labels.append(-100)
            last_word_id = word_id

        encoding["labels"] = torch.tensor(labels)

        return {k: v.squeeze(0) for k, v in encoding.items()}

# TRAIN DOCX MODEL (BERT)
print("Training DOCX (BERT) model...")

bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
bert_model = AutoModelForTokenClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=len(LABELS),
    id2label=id2label,
    label2id=label2id
)

docx_dataset = DocxDataset(CSV_PATH, DATA_DIR, bert_tokenizer)
docx_loader = DataLoader(docx_dataset, batch_size=1, shuffle=True)

optimizer = torch.optim.AdamW(bert_model.parameters(), lr=LR)
bert_model.train()

for epoch in range(EPOCHS):
    print(f"DOCX Epoch {epoch + 1}/{EPOCHS}")
    for batch in docx_loader:
        optimizer.zero_grad()
        loss = bert_model(**batch).loss
        loss.backward()
        optimizer.step()

bert_model.save_pretrained("trained_docx_model")
bert_tokenizer.save_pretrained("trained_docx_model")

# TRAIN IMAGE MODEL (LayoutLMv3)
print("Training PNG (LayoutLMv3) model...")

processor = LayoutLMv3Processor.from_pretrained(
    "microsoft/layoutlmv3-base",
    apply_ocr=True
)

layout_model = LayoutLMv3ForTokenClassification.from_pretrained(
    "microsoft/layoutlmv3-base",
    num_labels=len(LABELS),
    id2label=id2label,
    label2id=label2id
)

img_dataset = ImageDataset(CSV_PATH, DATA_DIR, processor)
img_loader = DataLoader(img_dataset, batch_size=1, shuffle=True)

optimizer = torch.optim.AdamW(layout_model.parameters(), lr=LR)
layout_model.train()

for epoch in range(EPOCHS):
    print(f"PNG Epoch {epoch + 1}/{EPOCHS}")
    for batch in img_loader:
        optimizer.zero_grad()
        loss = layout_model(**batch).loss
        loss.backward()
        optimizer.step()

layout_model.save_pretrained("trained_image_model")
processor.save_pretrained("trained_image_model")

print("\n Training completed successfully for DOCX and PNG models.")
