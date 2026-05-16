"""
Text preprocessing utilities for resume and job description cleaning.
"""

import re


def clean_text(text: str) -> str:
    """
    Clean and normalize text by:
    - Converting to lowercase
    - Removing special characters
    - Normalizing whitespace
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text string
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters, keep only alphanumeric and spaces
    text = re.sub(r"[^a-z0-9\s]", "", text)
    
    # Normalize whitespace (replace multiple spaces with single space)
    text = re.sub(r"\s+", " ", text)
    
    # Strip leading/trailing whitespace
    return text.strip()


def batch_clean_texts(texts: list) -> list:
    """
    Clean a batch of texts.
    
    Args:
        texts: List of text strings
        
    Returns:
        List of cleaned text strings
    """
    return [clean_text(text) for text in texts]
