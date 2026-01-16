from __future__ import annotations

"""
Episodic Memory for Long-Term Experience Storage.

Implements episodic memory separate from working memory:
1. Stores successful reasoning chains with context
2. Retrieves similar past experiences
3. Uses contrastive learning for similarity
4. Supports memory consolidation (pruning old, strengthening useful)

Reference:
- Tulving (1972) - Episodic vs semantic memory
- McClelland et al. (1995) - Complementary learning systems
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, List, Tuple
import math


class EpisodicMemory(nn.Module):
    """
    Long-term episodic memory for storing experiences.
    
    Unlike working memory (short-term, temporary), episodic memory:
    - Stores successful experiences long-term
    - Retrieves based on similarity
    - Consolidates and prunes over time
    
    Args:
        dim: Hidden dimension
        max_episodes: Maximum number of stored episodes
        similarity_threshold: Min similarity for retrieval
    """
    
    def __init__(
        self,
        dim: int = 512,
        max_episodes: int = 1000,
        similarity_threshold: float = 0.5,
        consolidation_interval: int = 100,
    ):
        super().__init__()
        self.dim = dim
        self.max_episodes = max_episodes
        self.similarity_threshold = similarity_threshold
        self.consolidation_interval = consolidation_interval
        
        # Episode storage (not nn.Parameter - managed separately)
        self.register_buffer(
            'episode_keys', 
            torch.zeros(max_episodes, dim)
        )
        self.register_buffer(
            'episode_values',
            torch.zeros(max_episodes, dim)
        )
        self.register_buffer(
            'episode_rewards',
            torch.zeros(max_episodes)
        )
        self.register_buffer(
            'episode_counts',
            torch.zeros(max_episodes)  # How often retrieved
        )
        self.register_buffer(
            'episode_ages',
            torch.zeros(max_episodes)  # Time since storage
        )
        
        # Pointer to next write position
        self.register_buffer('write_ptr', torch.tensor(0))
        self.register_buffer('num_stored', torch.tensor(0))
        
        # Key/value projection for encoding
        self.key_encoder = nn.Linear(dim, dim)
        self.value_encoder = nn.Linear(dim, dim)
        self.query_encoder = nn.Linear(dim, dim)
        
        # Output projection
        self.output_proj = nn.Linear(dim, dim)
        
        # Statistics
        self.total_queries = 0
        self.successful_retrievals = 0
    
    def store(
        self,
        context: Tensor,
        response: Tensor,
        reward: float = 1.0,
    ):
        """
        Store an episode (successful reasoning chain).
        
        Args:
            context: Context/question embedding (batch, dim) or (dim,)
            response: Response/answer embedding (batch, dim) or (dim,)
            reward: Reward signal (higher = more important)
        """
        # Handle batched input
        if context.dim() == 1:
            context = context.unsqueeze(0)
            response = response.unsqueeze(0)
        
        batch_size = context.shape[0]
        
        with torch.no_grad():
            # Only store high-reward experiences
            if reward < 0.5:
                return
            
            # Encode key-value pairs
            keys = self.key_encoder(context).detach()
            values = self.value_encoder(response).detach()
            
            # Store each episode in batch
            for i in range(batch_size):
                idx = self.write_ptr.item()
                
                self.episode_keys[idx] = keys[i]
                self.episode_values[idx] = values[i]
                self.episode_rewards[idx] = reward
                self.episode_counts[idx] = 0
                self.episode_ages[idx] = 0
                
                # Update pointer (circular buffer)
                new_ptr = (self.write_ptr.item() + 1) % self.max_episodes
                self.write_ptr.fill_(new_ptr)
                new_count = min(self.num_stored.item() + 1, self.max_episodes)
                self.num_stored.fill_(new_count)
    
    def retrieve(
        self,
        query: Tensor,
        top_k: int = 5,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Retrieve similar past episodes.
        
        Args:
            query: Query embedding (batch, dim) or (dim,)
            top_k: Number of episodes to retrieve
            
        Returns:
            (retrieved_values, similarities, indices)
        """
        if query.dim() == 1:
            query = query.unsqueeze(0)
        
        batch_size = query.shape[0]
        self.total_queries += batch_size
        
        # No memories stored yet
        if self.num_stored == 0:
            return (
                torch.zeros(batch_size, top_k, self.dim, device=query.device),
                torch.zeros(batch_size, top_k, device=query.device),
                torch.zeros(batch_size, top_k, dtype=torch.long, device=query.device),
            )
        
        # Encode query
        query_encoded = self.query_encoder(query)  # (batch, dim)
        
        # Compute similarities with all stored episodes
        num_stored = self.num_stored.item()
        keys = self.episode_keys[:num_stored]  # (num_stored, dim)
        
        # Cosine similarity
        query_norm = F.normalize(query_encoded, dim=-1)  # (batch, dim)
        keys_norm = F.normalize(keys, dim=-1)  # (num_stored, dim)
        similarities = torch.matmul(query_norm, keys_norm.T)  # (batch, num_stored)
        
        # Get top-k
        actual_k = min(top_k, num_stored)
        top_sims, top_indices = torch.topk(similarities, actual_k, dim=-1)
        
        # Retrieve values
        retrieved_values = self.episode_values[top_indices]  # (batch, k, dim)
        
        # Update retrieval counts
        with torch.no_grad():
            for idx in top_indices.flatten():
                if top_sims.flatten()[idx.item() % actual_k] > self.similarity_threshold:
                    self.episode_counts[idx.item()] += 1
                    self.successful_retrievals += 1
        
        return retrieved_values, top_sims, top_indices
    
    def recall(
        self,
        query: Tensor,
        return_details: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict]:
        """
        Recall relevant information from episodic memory.
        
        Similar to retrieve but produces a single output vector.
        
        Args:
            query: Query embedding
            return_details: If True, return retrieval details
            
        Returns:
            Recalled information
        """
        if query.dim() == 1:
            query = query.unsqueeze(0)
        
        # Retrieve top-k similar episodes
        retrieved, similarities, indices = self.retrieve(query, top_k=5)
        
        # Weight by similarity
        weights = F.softmax(similarities, dim=-1).unsqueeze(-1)  # (batch, k, 1)
        weighted = (retrieved * weights).sum(dim=1)  # (batch, dim)
        
        # Project output
        output = self.output_proj(weighted)
        
        if return_details:
            return output, {
                'retrieved_values': retrieved,
                'similarities': similarities,
                'indices': indices,
            }
        
        return output
    
    def consolidate(self):
        """
        Memory consolidation: prune unused, strengthen important.
        
        This mimics sleep-based memory consolidation.
        """
        if self.num_stored == 0:
            return
        
        num_stored = self.num_stored.item()
        
        with torch.no_grad():
            # Age all memories
            self.episode_ages[:num_stored] += 1
            
            # Calculate importance score
            # High reward + frequently retrieved + recent = important
            importance = (
                self.episode_rewards[:num_stored] * 0.4 +
                torch.log1p(self.episode_counts[:num_stored]) * 0.3 +
                torch.exp(-self.episode_ages[:num_stored] / 100) * 0.3
            )
            
            # Find memories to prune (low importance and old)
            prune_threshold = importance.mean() - importance.std()
            prune_mask = importance < prune_threshold
            
            # Don't prune if we haven't filled the buffer
            if self.num_stored < self.max_episodes * 0.9:
                return
            
            # Mark pruned memories as available for overwrite
            prune_indices = prune_mask.nonzero().flatten()
            for idx in prune_indices[:10]:  # Prune up to 10 at a time
                self.episode_rewards[idx] = 0
                self.episode_counts[idx] = 0
    
    def forward(
        self,
        query: Tensor,
        context: Optional[Tensor] = None,
        response: Optional[Tensor] = None,
        reward: float = 0.0,
        mode: str = 'recall',
    ) -> Tensor:
        """
        Forward pass: recall, store, or both.
        
        Args:
            query: Query for recall
            context: Context to store (if mode='store' or 'both')
            response: Response to store
            reward: Reward for storage
            mode: 'recall', 'store', or 'both'
            
        Returns:
            Recalled information (if recall mode)
        """
        output = None
        
        if mode in ['recall', 'both']:
            output = self.recall(query)
        
        if mode in ['store', 'both'] and context is not None and response is not None:
            self.store(context, response, reward)
        
        return output if output is not None else torch.zeros_like(query)
    
    def get_stats(self) -> Dict:
        """Get memory statistics."""
        num_stored = self.num_stored.item()
        return {
            'num_stored': num_stored,
            'max_episodes': self.max_episodes,
            'fill_rate': num_stored / self.max_episodes,
            'total_queries': self.total_queries,
            'successful_retrievals': self.successful_retrievals,
            'hit_rate': self.successful_retrievals / max(self.total_queries, 1),
            'avg_reward': self.episode_rewards[:num_stored].mean().item() if num_stored > 0 else 0,
            'avg_age': self.episode_ages[:num_stored].mean().item() if num_stored > 0 else 0,
        }
    
    def clear(self):
        """Clear all stored episodes."""
        self.episode_keys.zero_()
        self.episode_values.zero_()
        self.episode_rewards.zero_()
        self.episode_counts.zero_()
        self.episode_ages.zero_()
        self.write_ptr.zero_()
        self.num_stored.zero_()
        self.total_queries = 0
        self.successful_retrievals = 0


class EpisodicReplayBuffer(nn.Module):
    """
    Experience replay buffer for training.
    
    Stores (input, target, reward) tuples for replay during training.
    Prioritizes high-reward experiences.
    
    Args:
        max_size: Maximum buffer size
        dim: Hidden dimension (for embeddings)
    """
    
    def __init__(
        self,
        max_size: int = 10000,
        dim: int = 512,
    ):
        super().__init__()
        self.max_size = max_size
        self.dim = dim
        
        # Simple list-based storage (not on GPU)
        self.experiences = []
        self.priorities = []
    
    def store(
        self,
        input_ids: Tensor,
        target_ids: Tensor,
        reward: float = 1.0,
    ):
        """Store an experience."""
        experience = {
            'input': input_ids.detach().cpu(),
            'target': target_ids.detach().cpu(),
            'reward': reward,
        }
        
        if len(self.experiences) >= self.max_size:
            # Remove lowest priority
            min_idx = self.priorities.index(min(self.priorities))
            self.experiences.pop(min_idx)
            self.priorities.pop(min_idx)
        
        self.experiences.append(experience)
        self.priorities.append(reward)
    
    def sample(
        self,
        batch_size: int,
        device: torch.device = None,
    ) -> Optional[Dict[str, Tensor]]:
        """Sample a batch for replay."""
        if len(self.experiences) < batch_size:
            return None
        
        # Priority sampling
        probs = torch.tensor(self.priorities)
        probs = F.softmax(probs, dim=0)
        indices = torch.multinomial(probs, batch_size, replacement=False)
        
        inputs = []
        targets = []
        rewards = []
        
        for idx in indices:
            exp = self.experiences[idx]
            inputs.append(exp['input'])
            targets.append(exp['target'])
            rewards.append(exp['reward'])
        
        batch = {
            'input': torch.stack(inputs),
            'target': torch.stack(targets),
            'reward': torch.tensor(rewards),
        }
        
        if device is not None:
            batch = {k: v.to(device) for k, v in batch.items()}
        
        return batch
    
    def __len__(self):
        return len(self.experiences)
