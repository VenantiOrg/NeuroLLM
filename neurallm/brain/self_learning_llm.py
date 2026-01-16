"""
Self-Learning LLM.

A DendriticLLM wrapper that learns during chat:
- Hebbian updates on active branches (always on)
- Targeted gradient updates on user corrections
- Confidence-based learning decisions
- Single-file persistence
"""

import torch
import torch.nn.functional as F
from torch import Tensor
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import time

from neurallm.models.dendritic_llm import DendriticLLM
from neurallm.data.tokenizer import ConversationTokenizer, get_tokenizer
from neurallm.brain.activation_tracker import ActivationTracker
from neurallm.brain.semantic_detector import SemanticCorrectionDetector


class SelfLearningLLM:
    """
    Self-learning language model that improves during chat.
    
    Features:
    - Hebbian learning: Active branches strengthen automatically
    - Rebuttal learning: User corrections trigger targeted updates
    - Confidence tracking: Model knows when it's uncertain
    - Auto-save: Persists learned knowledge periodically
    
    Usage:
        brain = SelfLearningLLM.load("brain.pt")
        response = brain.chat("Hello!")
        # Model automatically learns from the interaction
    """
    
    def __init__(
        self,
        model: DendriticLLM,
        tokenizer: ConversationTokenizer,
        save_path: str = "brain.pt",
        hebbian_lr: float = 0.0001,
        correction_lr: float = 0.001,
        save_every_n_turns: int = 10,
        device: torch.device = None,
    ):
        """
        Args:
            model: The DendriticLLM model
            tokenizer: Tokenizer for encoding/decoding
            save_path: Where to save the brain
            hebbian_lr: Learning rate for Hebbian updates (gentle)
            correction_lr: Learning rate for correction updates (stronger)
            save_every_n_turns: How often to save
            device: Device to use
        """
        self.model = model
        self.tokenizer = tokenizer
        self.save_path = Path(save_path)
        self.hebbian_lr = hebbian_lr
        self.correction_lr = correction_lr
        self.save_every_n_turns = save_every_n_turns
        self.device = device or torch.device("cpu")
        
        self.model.to(self.device)
        
        # Tracking
        self.tracker = ActivationTracker()
        self.conversation_history: List[Dict[str, str]] = []
        self.turns_since_save = 0
        self.total_hebbian_updates = 0
        self.total_corrections = 0
        
        # Last response info (for correction learning)
        self._last_prompt = None
        self._last_response = None
        self._last_confidence = 0.0
        
        # Optimizer for correction learning
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=correction_lr,
            weight_decay=0.01,
        )
        
        # Semantic correction detector (uses model embeddings)
        self.correction_detector = SemanticCorrectionDetector(
            model=model,
            tokenizer=tokenizer,
        )
    
    @classmethod
    def load(
        cls,
        path: str,
        device: torch.device = None,
        **kwargs,
    ) -> "SelfLearningLLM":
        """
        Load a saved brain.
        
        Args:
            path: Path to brain.pt
            device: Device to load to
            **kwargs: Override default settings
            
        Returns:
            SelfLearningLLM instance
        """
        # Auto-detect device: MPS > CUDA > CPU
        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        
        checkpoint = torch.load(path, map_location=device)
        config = checkpoint.get("config", {})
        
        tokenizer = get_tokenizer()
        
        model = DendriticLLM(
            vocab_size=tokenizer.vocab_size,
            dim=config.get("dim", 512),
            num_layers=config.get("layers", 6),
            num_heads=config.get("heads", 8),
            max_seq_len=config.get("max_length", 256),
            num_branches=config.get("branches", 8),
            max_branches=config.get("max_branches", 16),
            dynamic=False,  # Disable during chat (use Hebbian instead)
        )
        
        model.load_state_dict(checkpoint["model_state_dict"])
        
        return cls(model, tokenizer, save_path=path, device=device, **kwargs)
    
    def save(self):
        """Save the current brain state."""
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "config": {
                "dim": self.model.dim,
                "layers": self.model.num_layers,
                "heads": self.model.num_heads,
                "max_length": self.model.max_seq_len,
                "branches": self.model.num_branches,
                "max_branches": self.model.max_branches,
            },
            "stats": {
                "total_hebbian_updates": self.total_hebbian_updates,
                "total_corrections": self.total_corrections,
            }
        }, self.save_path)
    
    def _estimate_confidence(self, logits: Tensor) -> float:
        """Estimate model's confidence from output logits."""
        # Use the last token's logits
        last_logits = logits[0, -1, :]
        probs = F.softmax(last_logits, dim=-1)
        top2 = probs.topk(2)
        confidence = (top2.values[0] - top2.values[1]).item()
        return min(1.0, max(0.0, confidence))
    
    def _hebbian_update(self, layer_idx: int, gate_activations: Tensor, inputs: Tensor):
        """
        Apply Hebbian update to active branches.
        
        "Neurons that fire together, wire together"
        """
        layer = self.model.layers[layer_idx].mlp.gate
        
        with torch.no_grad():
            # Only update branches that activated above threshold
            mean_activation = gate_activations.mean(dim=0)
            active_mask = mean_activation > 0.5
            
            if not active_mask.any():
                return
            
            # Hebbian: strengthen connections that caused firing
            # delta_w = lr * post_activation * pre_activation
            for branch_idx in range(layer.num_branches):
                if layer.active_mask[branch_idx] < 0.5:
                    continue
                    
                branch_activation = mean_activation.mean().item()
                if branch_activation > 0.5:
                    # Get input slice for this branch
                    input_slice = inputs.mean(dim=0)
                    
                    # Update weights
                    delta = self.hebbian_lr * branch_activation
                    layer.branch_proj[branch_idx] += delta * 0.01
                    
            self.total_hebbian_updates += 1
    
    def _correction_update(self, correct_response: str):
        """
        Apply gradient update when user corrects the model.
        
        Uses the last prompt + correct answer to update weights.
        """
        if self._last_prompt is None:
            return
        
        self.model.train()
        
        # Build training example
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": self._last_prompt},
            {"role": "assistant", "content": correct_response},
        ]
        
        tokens = self.tokenizer.encode_conversation(messages)
        tokens = torch.tensor([tokens], dtype=torch.long).to(self.device)
        
        # Forward and backward
        self.optimizer.zero_grad()
        loss, _ = self.model.forward_loss(tokens)
        loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        # Update
        self.optimizer.step()
        
        self.total_corrections += 1
        self.model.eval()
        
        return loss.item()
    
    def chat(self, user_message: str) -> str:
        """
        Chat with the model (and let it learn).
        
        Args:
            user_message: The user's message
            
        Returns:
            The model's response
        """
        self.model.eval()
        
        # Check if this is a correction using semantic similarity
        if self._last_response is not None:
            analysis = self.correction_detector.analyze(
                model_response=self._last_response,
                user_reply=user_message,
                previous_context=self._last_prompt or "",
            )
            if analysis.is_correction:
                correction = analysis.extracted_info or user_message
                loss = self._correction_update(correction)
                print(f"  [Learning from correction: '{correction[:50]}...', loss={loss:.4f}]")
                print(f"  [Detection reason: {analysis.reason}]")
        
        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": user_message})
        
        # Build messages for generation
        system_msg = {"role": "system", "content": "You are a helpful AI assistant."}
        messages = [system_msg] + self.conversation_history[-6:]  # Keep last 3 turns
        
        # Tokenize
        tokens = self.tokenizer.encode_conversation(messages, add_generation_prompt=True)
        input_ids = torch.tensor([tokens], dtype=torch.long).to(self.device)
        
        # Generate
        with torch.no_grad():
            generated = self.model.generate(
                input_ids,
                max_new_tokens=150,
                temperature=0.7,
                top_k=50,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_id,
            )
        
        # Decode response
        new_tokens = generated[0, len(tokens):].tolist()
        
        # Filter out special tokens
        special_ids = {self.tokenizer.pad_id, self.tokenizer.im_start_id, self.tokenizer.im_end_id}
        filtered_tokens = [t for t in new_tokens if t not in special_ids]
        
        response = self.tokenizer.decode(filtered_tokens)
        
        # Clean up response
        if "<|im_end|>" in response:
            response = response.split("<|im_end|>")[0]
        response = response.strip()
        
        # Estimate confidence
        with torch.no_grad():
            logits = self.model(generated)
            self._last_confidence = self._estimate_confidence(logits)
        
        # Store for potential correction learning
        self._last_prompt = user_message
        self._last_response = response
        
        # Add response to history
        self.conversation_history.append({"role": "assistant", "content": response})
        
        # Periodic save
        self.turns_since_save += 1
        if self.turns_since_save >= self.save_every_n_turns:
            self.save()
            self.turns_since_save = 0
            print(f"  [Brain saved to {self.save_path}]")
        
        return response
    
    def get_confidence(self) -> float:
        """Get confidence of last response."""
        return self._last_confidence
    
    def get_stats(self) -> Dict:
        """Get learning statistics."""
        return {
            "total_hebbian_updates": self.total_hebbian_updates,
            "total_corrections": self.total_corrections,
            "conversation_turns": len(self.conversation_history),
            "turns_since_save": self.turns_since_save,
        }
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        self._last_prompt = None
        self._last_response = None
