"""
Semantic Correction Detector.

Uses model embeddings to detect when a user is providing
correcting information, without relying on regex patterns.
"""

import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class CorrectionAnalysis:
    """Result of semantic correction analysis."""
    is_correction: bool
    confidence: float
    similarity: float
    extracted_info: Optional[str] = None
    reason: str = ""


class SemanticCorrectionDetector:
    """
    Detects corrections using semantic similarity.
    
    Instead of regex patterns, compares embeddings to detect:
    1. Low similarity between response and user reply (contradiction)
    2. Short, direct user messages (correction style)
    3. Semantic shift indicating new information
    
    Usage:
        detector = SemanticCorrectionDetector(model)
        result = detector.analyze(
            model_response="The capital of France is London",
            user_reply="No, it's Paris"
        )
        if result.is_correction:
            print(f"Correction detected: {result.extracted_info}")
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        contradiction_threshold: float = 0.35,  # Lowered for better sensitivity
        correction_length_threshold: int = 30,
    ):
        """
        Args:
            model: The DendriticLLM model
            tokenizer: Tokenizer for encoding
            contradiction_threshold: Similarity below this = contradiction
            correction_length_threshold: Short messages more likely corrections
        """
        self.model = model
        self.tokenizer = tokenizer
        self.contradiction_threshold = contradiction_threshold
        self.correction_length_threshold = correction_length_threshold
    
    def get_embedding(self, text: str) -> Tensor:
        """
        Get semantic embedding for text using model's hidden states.
        
        Uses mean pooling of the last hidden layer.
        """
        tokens = self.tokenizer.encode(text)
        tokens = torch.tensor([tokens], dtype=torch.long)
        
        device = next(self.model.parameters()).device
        tokens = tokens.to(device)
        
        with torch.no_grad():
            # Get hidden states from model
            # We need to access the intermediate representations
            hidden = self._get_hidden_states(tokens)
            
            # Mean pool across sequence length
            embedding = hidden.mean(dim=1)  # (1, dim)
            
            # Normalize
            embedding = F.normalize(embedding, p=2, dim=-1)
        
        return embedding.squeeze(0)  # (dim,)
    
    def _get_hidden_states(self, tokens: Tensor) -> Tensor:
        """Get hidden states from the model."""
        # Get embeddings
        x = self.model.tok_embedding(tokens)
        
        # Pass through transformer layers
        for layer in self.model.layers:
            x = layer(x)
        
        # Final norm
        x = self.model.norm(x)
        
        return x
    
    def cosine_similarity(self, emb1: Tensor, emb2: Tensor) -> float:
        """Compute cosine similarity between two embeddings."""
        return F.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item()
    
    def analyze(
        self,
        model_response: str,
        user_reply: str,
        previous_context: str = "",
    ) -> CorrectionAnalysis:
        """
        Analyze if user reply is a correction.
        
        Args:
            model_response: What the model said
            user_reply: What the user replied
            previous_context: Optional context (user's original question)
            
        Returns:
            CorrectionAnalysis with detection results
        """
        # Get embeddings
        response_emb = self.get_embedding(model_response)
        reply_emb = self.get_embedding(user_reply)
        
        # Compute similarity
        similarity = self.cosine_similarity(response_emb, reply_emb)
        
        # Factors indicating correction:
        # 1. Low semantic similarity (contradiction)
        is_contradicting = similarity < self.contradiction_threshold
        is_very_different = similarity < 0.25  # Very strong signal
        
        # 2. Short, direct message
        word_count = len(user_reply.split())
        is_short_direct = word_count < self.correction_length_threshold
        
        # 3. Contains negation signals (soft check, not regex)
        negation_words = {'no', 'not', 'wrong', 'incorrect', 'actually', 'but', 'however', 'answer'}
        # Strip punctuation from words for matching
        import string
        reply_words = set(
            word.strip(string.punctuation).lower() 
            for word in user_reply.split()
        )
        has_negation = bool(negation_words & reply_words)
        
        # Combine signals
        correction_score = 0.0
        reasons = []
        
        # Key insight: require EITHER negation words OR very low similarity
        # Low similarity alone (e.g., "Thanks!") is not enough
        if has_negation:
            correction_score += 0.4
            reasons.append("contains negation")
            if is_contradicting:
                correction_score += 0.2
                reasons.append(f"low similarity ({similarity:.2f})")
        elif is_very_different:
            # Very different semantics without negation could still be correction
            correction_score += 0.3
            reasons.append(f"very different ({similarity:.2f})")
        
        if is_short_direct and correction_score > 0:
            correction_score += 0.2
            reasons.append("short message")
        
        # If we have context, check if reply is more similar to context than response
        if previous_context and correction_score > 0:
            context_emb = self.get_embedding(previous_context)
            reply_to_context = self.cosine_similarity(reply_emb, context_emb)
            if reply_to_context > similarity:
                correction_score += 0.1
                reasons.append("reply relates to original question")
        
        is_correction = correction_score >= 0.5
        
        # Extract the correcting information
        extracted = None
        if is_correction:
            extracted = self._extract_correction(user_reply)
        
        return CorrectionAnalysis(
            is_correction=is_correction,
            confidence=min(1.0, correction_score),
            similarity=similarity,
            extracted_info=extracted,
            reason=", ".join(reasons) if reasons else "no correction signals",
        )
    
    def _extract_correction(self, user_reply: str) -> str:
        """
        Extract the correcting information from user's reply.
        
        Simple heuristic: remove common correction prefixes.
        """
        reply = user_reply.strip()
        
        # Common prefixes to remove
        prefixes = [
            "no,", "no ", "wrong,", "wrong ", "actually,", "actually ",
            "that's not correct,", "that's wrong,", "it's ", "it is ",
            "the answer is ", "the correct answer is ", "should be ",
        ]
        
        reply_lower = reply.lower()
        for prefix in prefixes:
            if reply_lower.startswith(prefix):
                reply = reply[len(prefix):].strip()
                reply_lower = reply.lower()
        
        return reply if reply else user_reply
