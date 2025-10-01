import os
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
import cv2
import numpy as np
from typing import List, Dict

class DocumentLoader:
    def __init__(self, docs_path: str):
        self.docs_path = Path(docs_path)
        self.documents = []
    
    def load_markdown(self, file_path: Path) -> Dict[str, str]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return {
            'content': content,
            'source': file_path.name,
            'type': 'markdown'
        }
    
    def preprocess_image(self, image: Image.Image) -> Image.Image:
        img_array = np.array(image)
        
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = np.ones((1, 1), np.uint8)
        processed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return Image.fromarray(processed)
    
    def load_image_ocr(self, file_path: Path) -> Dict[str, str]:
        image = Image.open(file_path)
        
        processed_image = self.preprocess_image(image)
        
        custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.:,;-!? '
        
        text = pytesseract.image_to_string(processed_image, config=custom_config)
        
        return {
            'content': text.strip(),
            'source': file_path.name,
            'type': 'image_ocr'
        }
    
    def load_all_documents(self) -> List[Dict[str, str]]:
        if not self.docs_path.exists():
            raise FileNotFoundError(f"Docs path not found: {self.docs_path}")
        
        for file_path in self.docs_path.iterdir():
            if file_path.is_file():
                try:
                    if file_path.suffix.lower() in ['.md', '.txt']:
                        doc = self.load_markdown(file_path)
                        self.documents.append(doc)
                        print(f"Loaded: {file_path.name}")
                    
                    elif file_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                        doc = self.load_image_ocr(file_path)
                        self.documents.append(doc)
                        print(f"OCR processed: {file_path.name}")
                
                except Exception as e:
                    print(f"Error loading {file_path.name}: {e}")
        
        print(f"\nTotal documents loaded: {len(self.documents)}")
        return self.documents
    
    def get_documents(self) -> List[Dict[str, str]]:
        return self.documents