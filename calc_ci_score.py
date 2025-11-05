import textstat
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
from typing import Optional
import re


class CICalculator:
    def __init__(self, risk_factors: str):
        self.risk_factors = risk_factors
        self._finbert_tokenizer = None
        self._finbert_model = None
        self._bert_tokenizer = None
        self._bert_model = None

    def _calculate_fog_score(self):
        """Calculate Gunning Fog readability score."""
        return textstat.gunning_fog(self.risk_factors)
    
    def calculate_fog_score(self):
        """Public method to get Gunning Fog score."""
        return self._calculate_fog_score()
    
    def calculate_jargon_density(self, threshold: float = 0.3, chunk_size: int = 500):
        """Public method to get jargon density."""
        return self._calculate_jargon_density(threshold, chunk_size)
    
    def calculate_ci_score(self, alpha: float = 10.0, jargon_threshold: float = 0.3):
        """
        Calculate Complexity Index (CI) based on Gunning Fog score and jargon density.
        
        Formula: CI = Gunning Fog + alpha * Jargon Density
        
        Args:
            alpha: Weight factor for jargon density (default: 10.0)
            jargon_threshold: Threshold for jargon detection (default: 0.3)
        
        Returns:
            dict: Dictionary containing:
                - ci_score: float - The complexity index
                - fog_score: float - Gunning Fog score
                - jargon_density: float - Jargon density (0.0 to 1.0)
                - alpha: float - The alpha value used
        """
        fog_score = self._calculate_fog_score()
        jargon_density = self._calculate_jargon_density(threshold=jargon_threshold)
        ci_score = fog_score + alpha * jargon_density
        
        return {
            "ci_score": float(ci_score),
            "fog_score": float(fog_score),
            "jargon_density": float(jargon_density),
            "alpha": float(alpha)
        }

    def _get_models(self, device: Optional[str] = None):
        """Lazy load models to avoid loading them multiple times."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if self._finbert_tokenizer is None:
            print("Loading FinBERT model...")
            self._finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self._finbert_model = AutoModel.from_pretrained("ProsusAI/finbert")
            self._finbert_model = self._finbert_model.to(device)
            self._finbert_model.eval()
        
        if self._bert_tokenizer is None:
            print("Loading BERT model...")
            self._bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
            self._bert_model = AutoModel.from_pretrained("bert-base-uncased")
            self._bert_model = self._bert_model.to(device)
            self._bert_model.eval()
        
        return (self._finbert_tokenizer, self._finbert_model, 
                self._bert_tokenizer, self._bert_model)

    def _get_token_embeddings(self, text: str, tokenizer, model, device: Optional[str] = None):
        """
        Get embeddings for each token in the text.
        
        Returns:
            Dictionary mapping token to its embedding vector
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Tokenize text
        inputs = tokenizer(text, return_tensors="pt", truncation=True, 
                          max_length=512, padding=True).to(device)
        
        # Get embeddings
        with torch.no_grad():
            outputs = model(**inputs)
            # Use [CLS] token or average of all token embeddings
            # For token-level embeddings, we use the last hidden state
            embeddings = outputs.last_hidden_state[0]  # Shape: (seq_len, hidden_size)
        
        # Map tokens to embeddings
        tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        token_embeddings = {}
        
        for i, token in enumerate(tokens):
            # Skip special tokens
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            # Store normalized embedding
            embedding = embeddings[i].cpu().numpy()
            token_embeddings[token] = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        return token_embeddings

    def _cosine_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine distance between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 1.0
        
        cosine_sim = dot_product / (norm1 * norm2)
        # Convert similarity to distance (0 = identical, 1 = completely different)
        return 1 - cosine_sim

    def _is_valid_token(self, token: str) -> bool:
        """Check if token is valid (not just punctuation/subword markers)."""
        # Remove subword markers
        clean_token = token.replace('##', '').replace('Ġ', '')
        # Check if it's mostly punctuation or empty
        if not clean_token or len(clean_token) < 2:
            return False
        # Check if it's mostly punctuation
        if re.match(r'^[^\w\s]+$', clean_token):
            return False
        return True

    def _calculate_jargon_density(self, threshold: float = 0.3, chunk_size: int = 500):
        """
        Calculate financial jargon density using FinBERT vs BERT embeddings.
        
        This method compares token embeddings from FinBERT (financial domain) 
        with BERT (common English). Tokens with high semantic difference are 
        considered financial jargon.
        
        Args:
            threshold: Cosine distance threshold to classify a token as jargon.
                      Higher values = more strict (default: 0.3)
            chunk_size: Size of text chunks to process (BERT has 512 token limit)
        
        Returns:
            float: Jargon density as a proportion (0.0 to 1.0)
        """
        if not self.risk_factors or len(self.risk_factors.strip()) == 0:
            return 0.0
        
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            finbert_tokenizer, finbert_model, bert_tokenizer, bert_model = self._get_models(device)
            
            # Process text in chunks if needed
            text = self.risk_factors
            total_jargon_tokens = 0
            total_valid_tokens = 0
            
            # Split text into sentences/chunks for processing
            sentences = re.split(r'[.!?]+', text)
            chunks = []
            current_chunk = ""
            
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                if len(current_chunk) + len(sentence) < chunk_size:
                    current_chunk += sentence + ". "
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = sentence + ". "
            
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            # Process each chunk
            for chunk in chunks:
                if not chunk.strip():
                    continue
                
                # Get embeddings from both models
                finbert_embeddings = self._get_token_embeddings(
                    chunk, finbert_tokenizer, finbert_model, device
                )
                bert_embeddings = self._get_token_embeddings(
                    chunk, bert_tokenizer, bert_model, device
                )
                
                # Compare embeddings for common tokens
                # Get all unique tokens (normalized, without subword markers)
                finbert_tokens_normalized = {}
                bert_tokens_normalized = {}
                
                for token, emb in finbert_embeddings.items():
                    if not self._is_valid_token(token):
                        continue
                    # Normalize token (remove subword markers)
                    normalized = token.replace('##', '').replace('Ġ', '').lower()
                    finbert_tokens_normalized[normalized] = (token, emb)
                
                for token, emb in bert_embeddings.items():
                    if not self._is_valid_token(token):
                        continue
                    # Normalize token (remove subword markers)
                    normalized = token.replace('##', '').replace('Ġ', '').lower()
                    bert_tokens_normalized[normalized] = (token, emb)
                
                # Compare tokens that appear in both
                common_tokens = set(finbert_tokens_normalized.keys()) & set(bert_tokens_normalized.keys())
                
                for normalized_token in common_tokens:
                    total_valid_tokens += 1
                    
                    finbert_token, finbert_emb = finbert_tokens_normalized[normalized_token]
                    bert_token, bert_emb = bert_tokens_normalized[normalized_token]
                    
                    # Calculate cosine distance
                    distance = self._cosine_distance(finbert_emb, bert_emb)
                    
                    # If distance is high, token is domain-specific jargon
                    if distance > threshold:
                        total_jargon_tokens += 1
            
            # Calculate jargon density
            if total_valid_tokens == 0:
                return 0.0
            
            jargon_density = total_jargon_tokens / total_valid_tokens
            return float(jargon_density)
            
        except Exception as e:
            print(f"Error calculating jargon density: {e}")
            return 0.0

    

if __name__ == "__main__":
    # Simple test/demo when run directly
    test_text = """
    Risk Factors: Our business is subject to various risks that could materially 
    adversely affect our financial condition, results of operations, cash flows, 
    and the trading price of our common stock. These risks include, but are not 
    limited to, our ability to execute our business strategy, market conditions, 
    competition, regulatory changes, and our dependence on key personnel.
    """
    
    calculator = CICalculator(test_text)
    print("Testing CICalculator...")
    print(f"Fog Score: {calculator.calculate_fog_score():.2f}")
    print("Note: Run main.py for full analysis with filings.")
