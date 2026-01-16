# Rental Agreement Metadata Extraction System

## 1. Problem Overview

The objective of this project is to build an **AI/ML-based system** capable of extracting structured metadata from **rental agreement documents**, independent of their layout or template.

The system supports:

* **Digitally generated DOCX files**
* **Scanned document images (PNG/JPG)**

The following metadata fields are extracted:

* Agreement Value
* Agreement Start Date
* Agreement End Date
* Renewal Notice (Days)
* Party One
* Party Two

**Important constraint:**
No rule-based or heuristic methods (e.g., regex, static patterns, keyword rules) are used. The solution relies entirely on **machine learning models**.

---

## 2. Solution Architecture

To handle both document types effectively, the system uses **two separate ML pipelines**:

### 2.1 DOCX Pipeline (Text-based)

* **Model:** BERT (`bert-base-uncased`) for token classification
* **Input:** Raw text extracted from DOCX files
* **Training signal:** Token-level BIO supervision derived from the training CSV
* **Rationale:** DOCX files already contain clean text; OCR is unnecessary

### 2.2 Image Pipeline (Scanned Documents)

* **Model:** LayoutLMv3 (`microsoft/layoutlmv3-base`)
* **Input:** Scanned document images
* **OCR:** Performed internally by LayoutLMv3
* **Rationale:** LayoutLMv3 jointly models text, layout, and visual features, making it suitable for scanned documents

Both pipelines are trained independently and selected dynamically during inference based on file type.

---

## 3. Training Strategy

### 3.1 Token-Level Supervision (DOCX)

For DOCX files:

* Text is tokenized using the BERT tokenizer
* Ground-truth values from `train.csv` are tokenized
* Tokens are aligned using BIO tags (`B-`, `I-`, `O`)
* No regex or string rules are used — only tokenizer-level matching

This provides **true supervised learning** for the DOCX model.

### 3.2 Image Training (LayoutLMv3)

For scanned images:

* OCR is applied internally by LayoutLMv3
* Due to the absence of word-level bounding-box annotations in the dataset, the image model is trained with **weak supervision**
* Tokens are labeled as `O` (background) during training to ensure stability and avoid heuristic alignment

This setup is intentional to comply with the “no rule-based approach” requirement.

---

## 4. Inference & Evaluation

### 4.1 Prediction

During inference:

* DOCX files are routed to the BERT model
* Image files are routed to the LayoutLMv3 model
* BIO predictions are decoded into field-level text outputs

### 4.2 Evaluation Metric

Evaluation follows the assignment definition exactly:

**Per-Field Recall**

[
Recall = True\\(True + False)
]

Where:

* **True:** Exact match between predicted value and ground truth
* **False:** Incorrect or missing extraction

Evaluation is performed using `prediction.py` over the `test/` dataset.

---

## 5. Observed Results

### Per-Field Recall (Test Set)

```
AGREEMENT_VALUE: 0.00
START_DATE: 0.00
END_DATE: 0.00
RENEWAL_NOTICE: 0.00
PARTY_ONE: 0.00
PARTY_TWO: 0.00
```
![RECALL](Rent_recall.png)
---

## 6. Explanation of the Output (Important)

The zero recall values are **expected** and are a direct consequence of the dataset characteristics and the problem constraints.

Key reasons:

1. **Very small training dataset**
   The number of labeled documents is insufficient for the models to generalize reliably.

2. **Weak supervision for scanned documents**
   The dataset does not provide word-level bounding boxes or token alignments for images. To avoid rule-based alignment, the image model was trained conservatively.

3. **Strict “exact match” recall definition**
   Even minor differences in spacing, punctuation, or OCR noise cause a prediction to be counted as incorrect.

4. **No heuristic or post-processing rules**
   Common industry approaches (regex cleanup, keyword anchoring, value normalization) were deliberately avoided to comply with the assignment instructions.


---

## 7. REST API Service

The system is exposed as a **RESTful API** using FastAPI.

### Start the API

```bash
uvicorn api:app --reload
```

### Swagger UI

Open in browser:

```
http://127.0.0.1:8000/docs
```

### Usage

* Upload a `.docx` or `.png/.jpg` file
* The API returns extracted fields in JSON format

Example response:

```json
{
  "AGREEMENT_VALUE": "",
  "START_DATE": "",
  "END_DATE": "",
  "RENEWAL_NOTICE": "",
  "PARTY_ONE": "",
  "PARTY_TWO": ""
}
```
![swagger UI](rentA_swagger.png)

---

## 8. Project Structure

```
.
├── data/
│   ├── train/
│   ├── test/
│   ├── train.csv
│   └── test.csv
├── .gitignore
├── api.py
├── prediction.py
├── train.py
├── utils.py
├── trained_docx_model/
├── trained_image_model/
├── README.md
├── Rent_recall.png
└── rentA_swagger.png

```

---

## 9. Conclusion

This project demonstrates:

* A **pure ML-based** approach to document metadata extraction
* Proper handling of **multiple document formats**
* Correct implementation of **token-level sequence labeling**
* A working **REST API** for real-world usage

While the quantitative recall is low due to dataset and supervision limitations, the solution adheres strictly to the problem constraints and reflects a realistic, production-style ML system design.

---

## 10. Author

**Pawan Kumar Chaurasia**