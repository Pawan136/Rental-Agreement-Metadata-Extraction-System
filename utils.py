from docx import Document
import cv2
import os

def extract_text_and_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    # DOCX → text only (will be skipped in training)
    if ext == ".docx":
        doc = Document(path)
        text = " ".join(p.text for p in doc.paragraphs)
        return text, None

    # IMAGE → image only (OCR done by LayoutLMv3)
    elif ext in [".png", ".jpg", ".jpeg"]:
        img = cv2.imread(path)

        if img is None:
            raise ValueError(f"OpenCV failed to load image: {path}")

        return None, img

    else:
        raise ValueError(f"Unsupported file type: {path}")
