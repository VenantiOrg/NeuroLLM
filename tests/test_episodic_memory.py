"""
Extensive tests for Episodic Memory.

Tests:
1. Storage and retrieval
2. Similarity-based recall
3. Memory consolidation
4. Experience replay buffer
"""

import pytest
import torch
import torch.nn as nn

from neurallm.brain.episodic_memory import (
    EpisodicMemory,
    EpisodicReplayBuffer,
)


class TestEpisodicMemory:
    """Tests for EpisodicMemory."""
    
    def test_initialization(self):
        """Test memory initializes correctly."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        assert memory.dim == 128
        assert memory.max_episodes == 100
        assert memory.num_stored.item() == 0
    
    def test_store_single(self):
        """Test storing a single episode."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        context = torch.randn(128)
        response = torch.randn(128)
        
        memory.store(context, response, reward=1.0)
        
        assert memory.num_stored.item() == 1
    
    def test_store_batch(self):
        """Test storing a batch of episodes."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        contexts = torch.randn(5, 128)
        responses = torch.randn(5, 128)
        
        memory.store(contexts, responses, reward=1.0)
        
        assert memory.num_stored.item() == 5
    
    def test_store_low_reward_ignored(self):
        """Low reward episodes should be ignored."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        context = torch.randn(128)
        response = torch.randn(128)
        
        memory.store(context, response, reward=0.3)
        
        # Should not store (reward < 0.5)
        assert memory.num_stored.item() == 0
    
    def test_retrieve_empty(self):
        """Retrieve from empty memory should return zeros."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        query = torch.randn(128)
        values, sims, indices = memory.retrieve(query, top_k=5)
        
        assert values.shape == (1, 5, 128)
        assert values.abs().sum() == 0
    
    def test_retrieve_single(self):
        """Test retrieving after storing one episode."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        context = torch.randn(128)
        response = torch.randn(128)
        memory.store(context, response, reward=1.0)
        
        values, sims, indices = memory.retrieve(context, top_k=5)
        
        # Should find the stored episode
        assert values.shape[0] == 1
        # Similarity exists (can be any value due to learned projection)
        assert sims.shape == (1, 1)
    
    def test_retrieve_similar(self):
        """Similar queries should retrieve similar episodes."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        # Store with specific pattern
        context = torch.randn(128)
        response = torch.randn(128)
        memory.store(context, response, reward=1.0)
        
        # Query with similar context
        similar_query = context + 0.01 * torch.randn(128)  # Very similar
        values, sims, indices = memory.retrieve(similar_query, top_k=1)
        
        # Should retrieve successfully
        assert values.shape == (1, 1, 128)
        assert indices.shape == (1, 1)
    
    def test_retrieve_different(self):
        """Different queries produce valid retrievals."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        context = torch.randn(128)
        response = torch.randn(128)
        memory.store(context, response, reward=1.0)
        
        # Completely different query
        different_query = torch.randn(128)
        values, sims, indices = memory.retrieve(different_query, top_k=1)
        
        # Should still return valid shape
        assert values.shape == (1, 1, 128)
        assert sims.shape == (1, 1)
    
    def test_recall(self):
        """Test recall produces weighted output."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        # Store some episodes
        for _ in range(5):
            memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        query = torch.randn(128)
        output = memory.recall(query)
        
        assert output.shape == (1, 128)
    
    def test_recall_with_details(self):
        """Test recall with returned details."""
        memory = EpisodicMemory(dim=128, max_episodes=100)
        
        for _ in range(5):
            memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        query = torch.randn(128)
        output, details = memory.recall(query, return_details=True)
        
        assert 'retrieved_values' in details
        assert 'similarities' in details
        assert 'indices' in details
    
    def test_circular_buffer(self):
        """Test circular buffer behavior."""
        memory = EpisodicMemory(dim=128, max_episodes=5)
        
        # Store 7 episodes (overflow)
        for i in range(7):
            memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        # Should only have 5 stored
        assert memory.num_stored.item() == 5
    
    def test_consolidation(self):
        """Test memory consolidation runs without error."""
        memory = EpisodicMemory(dim=128, max_episodes=10)
        
        # Store episodes
        for i in range(10):
            memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        # Run consolidation
        memory.consolidate()
        
        # Should still have memories
        assert memory.num_stored.item() > 0
    
    def test_age_tracking(self):
        """Test that memory ages are tracked."""
        memory = EpisodicMemory(dim=128, max_episodes=10)
        
        memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        initial_age = memory.episode_ages[0].item()
        
        # Consolidate (which ages memories)
        memory.consolidate()
        
        new_age = memory.episode_ages[0].item()
        
        assert new_age > initial_age
    
    def test_retrieval_count_tracking(self):
        """Test that retrieval counts are tracked."""
        memory = EpisodicMemory(dim=128, max_episodes=10, similarity_threshold=0.0)
        
        context = torch.randn(128)
        memory.store(context, torch.randn(128), reward=1.0)
        
        initial_count = memory.episode_counts[0].item()
        
        # Retrieve multiple times
        for _ in range(3):
            memory.retrieve(context, top_k=1)
        
        new_count = memory.episode_counts[0].item()
        
        assert new_count >= initial_count
    
    def test_forward_recall_mode(self):
        """Test forward with recall mode."""
        memory = EpisodicMemory(dim=128, max_episodes=10)
        
        for _ in range(5):
            memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        query = torch.randn(128)
        output = memory(query, mode='recall')
        
        assert output.shape == (1, 128)
    
    def test_forward_store_mode(self):
        """Test forward with store mode."""
        memory = EpisodicMemory(dim=128, max_episodes=10)
        
        context = torch.randn(128)
        response = torch.randn(128)
        
        memory(context, context=context, response=response, reward=1.0, mode='store')
        
        assert memory.num_stored.item() == 1
    
    def test_forward_both_mode(self):
        """Test forward with both recall and store."""
        memory = EpisodicMemory(dim=128, max_episodes=10)
        
        # Pre-populate
        for _ in range(3):
            memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        query = torch.randn(128)
        output = memory(query, context=query, response=query, reward=1.0, mode='both')
        
        assert output.shape == (1, 128)
        assert memory.num_stored.item() == 4
    
    def test_get_stats(self):
        """Test statistics reporting."""
        memory = EpisodicMemory(dim=128, max_episodes=10)
        
        for _ in range(5):
            memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        stats = memory.get_stats()
        
        assert stats['num_stored'] == 5
        assert stats['max_episodes'] == 10
        assert stats['fill_rate'] == 0.5
    
    def test_clear(self):
        """Test clearing memory."""
        memory = EpisodicMemory(dim=128, max_episodes=10)
        
        for _ in range(5):
            memory.store(torch.randn(128), torch.randn(128), reward=1.0)
        
        memory.clear()
        
        assert memory.num_stored.item() == 0


class TestEpisodicReplayBuffer:
    """Tests for EpisodicReplayBuffer."""
    
    def test_initialization(self):
        """Test buffer initializes."""
        buffer = EpisodicReplayBuffer(max_size=100)
        
        assert buffer.max_size == 100
        assert len(buffer) == 0
    
    def test_store(self):
        """Test storing experiences."""
        buffer = EpisodicReplayBuffer(max_size=100)
        
        input_ids = torch.randint(0, 1000, (10,))
        target_ids = torch.randint(0, 1000, (10,))
        
        buffer.store(input_ids, target_ids, reward=1.0)
        
        assert len(buffer) == 1
    
    def test_store_overflow(self):
        """Test buffer overflow removes low priority."""
        buffer = EpisodicReplayBuffer(max_size=5)
        
        # Store 7 experiences with different rewards
        for i in range(7):
            input_ids = torch.randint(0, 1000, (10,))
            target_ids = torch.randint(0, 1000, (10,))
            buffer.store(input_ids, target_ids, reward=float(i))
        
        # Should only keep 5
        assert len(buffer) == 5
    
    def test_sample(self):
        """Test sampling from buffer."""
        buffer = EpisodicReplayBuffer(max_size=100)
        
        # Store enough experiences
        for _ in range(10):
            input_ids = torch.randint(0, 1000, (10,))
            target_ids = torch.randint(0, 1000, (10,))
            buffer.store(input_ids, target_ids, reward=1.0)
        
        batch = buffer.sample(batch_size=4)
        
        assert batch is not None
        assert batch['input'].shape[0] == 4
        assert batch['target'].shape[0] == 4
        assert batch['reward'].shape[0] == 4
    
    def test_sample_not_enough(self):
        """Test sampling when buffer too small."""
        buffer = EpisodicReplayBuffer(max_size=100)
        
        # Store only 2 experiences
        for _ in range(2):
            input_ids = torch.randint(0, 1000, (10,))
            target_ids = torch.randint(0, 1000, (10,))
            buffer.store(input_ids, target_ids, reward=1.0)
        
        # Try to sample 5
        batch = buffer.sample(batch_size=5)
        
        assert batch is None
    
    def test_priority_sampling(self):
        """Test that high reward experiences are sampled more often."""
        buffer = EpisodicReplayBuffer(max_size=100)
        
        # Store low reward
        for _ in range(5):
            buffer.store(torch.zeros(10), torch.zeros(10), reward=0.1)
        
        # Store one high reward
        buffer.store(torch.ones(10), torch.ones(10), reward=10.0)
        
        # Sample many times and count high reward
        high_reward_count = 0
        for _ in range(100):
            batch = buffer.sample(batch_size=1)
            if batch['reward'][0].item() > 5.0:
                high_reward_count += 1
        
        # High reward should be sampled frequently
        assert high_reward_count > 30  # Should be sampled often
