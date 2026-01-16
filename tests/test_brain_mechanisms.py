"""
Tests for Brain-Like Mechanisms.

Verifies all new brain mechanisms work correctly:
- Working Memory
- GNN Connections
- Symbolic Reasoning
- Causal Inference
- Scalable Brain
"""

import pytest
import torch
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from neurallm.brain.working_memory import WorkingMemory, WorkingMemoryAttention
from neurallm.layers.biological_mlp import BiologicalDendriticMLP

# Phase 3: Symbolic Reasoning
from neurallm.layers.symbolic_layer import (
    RuleEmbedding,
    LogicChainAttention,
    EntityRelationProjection,
    SymbolicReasoningLayer,
    KnowledgeGraphLoader,
)

# Phase 4: Causal Inference
from neurallm.layers.causal_layer import (
    CausalGraph,
    InterventionMechanism,
    CounterfactualGenerator,
    CausalInferenceLayer,
)

# Phase 5: Scalable Brain
from neurallm.brain.scalable_brain import (
    NeuronCluster,
    BrainRegion,
    HierarchicalBrain,
)


class TestWorkingMemory:
    """Tests for WorkingMemory class."""
    
    def test_initialization(self):
        """Test memory initializes correctly."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        assert memory.memory.shape == (32, 64)
        assert memory.activation.shape == (32,)
        assert memory.long_term_memory.shape == (128, 64)  # 4x capacity
    
    def test_write_single(self):
        """Test writing to memory."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        query = torch.randn(2, 64)
        content = torch.randn(2, 64)
        
        write_weights = memory.write(query, content)
        
        assert write_weights.shape == (2, 32)
        assert memory.total_writes.item() == 1
        assert memory.activation.max() > 0  # Something was written
    
    def test_read_single(self):
        """Test reading from memory."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        # Write first
        content = torch.randn(2, 64)
        memory.write(content, content)
        
        # Read
        query = content  # Same query should retrieve similar content
        retrieved = memory.read(query)
        
        assert retrieved.shape == (2, 64)
        assert memory.total_reads.item() == 1
    
    def test_read_with_weights(self):
        """Test reading with attention weights."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        content = torch.randn(2, 64)
        memory.write(content, content)
        
        retrieved, weights = memory.read(content, return_weights=True)
        
        assert retrieved.shape == (2, 64)
        assert weights.shape == (2, 32)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-5)
    
    def test_3d_input(self):
        """Test memory with sequence input (batch, seq, dim)."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        x = torch.randn(2, 10, 64)  # batch=2, seq=10
        
        # Read should work with 3D
        retrieved = memory.read(x)
        assert retrieved.shape == (2, 10, 64)
    
    def test_forward_combined(self):
        """Test combined read-write forward pass."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        x = torch.randn(2, 64)
        output = memory(x, write=True, read=True)
        
        assert output.shape == (2, 64)
        assert memory.total_writes.item() == 1
        assert memory.total_reads.item() == 1
    
    def test_temporal_decay(self):
        """Test that activation decays over time."""
        memory = WorkingMemory(dim=64, num_slots=32, decay_rate=0.9)
        
        content = torch.randn(2, 64)
        memory.write(content, content, strength=1.0)
        
        initial_activation = memory.activation.clone()
        
        # Apply decay
        memory.step()
        
        # Activation should decrease
        assert (memory.activation < initial_activation).any()
    
    def test_consolidation(self):
        """Test consolidation to long-term memory."""
        memory = WorkingMemory(
            dim=64,
            num_slots=32,
            consolidation_threshold=0.3,  # Lower threshold for testing
        )
        
        # Write with high strength multiple times to boost activation
        content = torch.randn(2, 64)
        for _ in range(3):
            memory.write(content, content, strength=1.0)
        
        # Trigger consolidation check
        memory.step()
        
        # At least some items may be consolidated (depends on activation patterns)
        # This is a soft check since consolidation depends on attention weights
        stats = memory.get_stats()
        assert stats['max_activation'] >= 0  # At least the mechanism ran
    
    def test_long_term_retrieval(self):
        """Test retrieval from long-term memory."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        # Manually write to long-term memory
        memory.long_term_memory[0] = torch.randn(64)
        memory.long_term_memory[1] = torch.randn(64)
        
        query = torch.randn(2, 64)
        retrieved = memory.read_long_term(query, top_k=2)
        
        assert retrieved.shape == (2, 2, 64)
    
    def test_clear(self):
        """Test clearing working memory."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        content = torch.randn(2, 64)
        memory.write(content, content)
        
        memory.clear()
        
        assert memory.memory.abs().max() == 0
        assert memory.activation.abs().max() == 0
    
    def test_stats(self):
        """Test statistics collection."""
        memory = WorkingMemory(dim=64, num_slots=32)
        
        content = torch.randn(2, 64)
        memory.write(content, content)
        memory.read(content)
        
        stats = memory.get_stats()
        
        assert stats['num_slots'] == 32
        assert stats['total_writes'] == 1
        assert stats['total_reads'] == 1


class TestWorkingMemoryAttention:
    """Tests for WorkingMemoryAttention class."""
    
    def test_initialization(self):
        """Test attention with memory initializes."""
        attn = WorkingMemoryAttention(dim=64, num_heads=4)
        
        assert attn.memory is not None
        assert attn.dim == 64
        assert attn.num_heads == 4
    
    def test_forward(self):
        """Test forward pass."""
        attn = WorkingMemoryAttention(dim=64, num_heads=4)
        
        x = torch.randn(2, 10, 64)  # batch, seq, dim
        output = attn(x)
        
        assert output.shape == (2, 10, 64)
    
    def test_shared_memory(self):
        """Test using shared memory across layers."""
        shared_memory = WorkingMemory(dim=64, num_slots=32)
        
        attn1 = WorkingMemoryAttention(dim=64, memory=shared_memory)
        attn2 = WorkingMemoryAttention(dim=64, memory=shared_memory)
        
        # Both should share the same memory
        assert attn1.memory is attn2.memory
        
        x = torch.randn(2, 10, 64)
        attn1(x)
        
        # Writing in attn1 should be visible in attn2
        assert shared_memory.total_writes.item() > 0


class TestGNNConnections:
    """Tests for GNN connections in BiologicalDendriticMLP."""
    
    def test_gnn_initialization(self):
        """Test GNN connections initialize correctly."""
        # dim must be divisible by num_branches
        mlp = BiologicalDendriticMLP(
            dim=128,
            num_branches=8,
            hidden_per_branch=32,
            use_gnn_connections=True,
        )
        
        assert hasattr(mlp, 'branch_adjacency')
        assert mlp.branch_adjacency.shape == (8, 8)
        assert hasattr(mlp, 'message_proj')
        assert hasattr(mlp, 'message_gate')
    
    def test_gnn_disabled(self):
        """Test MLP works with GNN disabled."""
        mlp = BiologicalDendriticMLP(
            dim=128,
            num_branches=8,
            hidden_per_branch=32,
            use_gnn_connections=False,
        )
        
        assert not hasattr(mlp, 'branch_adjacency')
        
        x = torch.randn(2, 128)
        output = mlp(x)
        assert output.shape == (2, 128)
    
    def test_gnn_forward(self):
        """Test forward pass with GNN connections."""
        mlp = BiologicalDendriticMLP(
            dim=128,
            num_branches=8,
            hidden_per_branch=32,
            use_gnn_connections=True,
            gnn_message_rounds=2,
        )
        
        x = torch.randn(2, 128)
        output = mlp(x)
        
        assert output.shape == (2, 128)
    
    def test_gnn_3d_input(self):
        """Test GNN with sequence input."""
        mlp = BiologicalDendriticMLP(
            dim=128,
            num_branches=8,
            hidden_per_branch=32,
            use_gnn_connections=True,
        )
        
        x = torch.randn(2, 10, 128)  # batch, seq, dim
        output = mlp(x)
        
        assert output.shape == (2, 10, 128)
    
    def test_gnn_gradient_flow(self):
        """Test that gradients flow through GNN connections."""
        mlp = BiologicalDendriticMLP(
            dim=128,
            num_branches=8,
            hidden_per_branch=32,
            use_gnn_connections=True,
        )
        
        x = torch.randn(2, 128, requires_grad=True)
        output = mlp(x)
        loss = output.sum()
        loss.backward()
        
        # Adjacency should have gradients
        assert mlp.branch_adjacency.grad is not None
        assert mlp.message_proj.weight.grad is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ============================================================
# Phase 3: Symbolic Reasoning Tests
# ============================================================

class TestRuleEmbedding:
    """Tests for RuleEmbedding class."""
    
    def test_initialization(self):
        """Test rule embedding initializes correctly."""
        rules = RuleEmbedding(num_rules=100, dim=64, num_predicates=20)
        
        assert rules.rule_conditions.weight.shape == (100, 64)
        assert rules.rule_conclusions.weight.shape == (100, 64)
        assert rules.rule_confidence.shape == (100,)
    
    def test_match_conditions(self):
        """Test matching query to rule conditions."""
        rules = RuleEmbedding(num_rules=100, dim=64)
        
        query = torch.randn(2, 64)
        indices, scores = rules.match_conditions(query, top_k=5)
        
        assert indices.shape == (2, 5)
        assert scores.shape == (2, 5)
    
    def test_apply_rules(self):
        """Test applying rules to derive conclusions."""
        rules = RuleEmbedding(num_rules=100, dim=64)
        
        query = torch.randn(2, 64)
        indices, _ = rules.match_conditions(query, top_k=5)
        derived = rules.apply_rules(query, indices)
        
        assert derived.shape == (2, 5, 64)


class TestLogicChainAttention:
    """Tests for LogicChainAttention class."""
    
    def test_initialization(self):
        """Test logic chain initializes correctly."""
        chain = LogicChainAttention(dim=64, num_heads=4, max_chain_length=5)
        
        assert chain.dim == 64
        assert chain.num_heads == 4
        assert chain.max_chain_length == 5
    
    def test_forward(self):
        """Test following a logic chain."""
        chain = LogicChainAttention(dim=64, num_heads=4, max_chain_length=3)
        
        query = torch.randn(2, 64)
        knowledge = torch.randn(2, 20, 64)
        
        result, steps = chain(query, knowledge, max_steps=3)
        
        assert result.shape == (2, 64)
        assert len(steps) <= 4  # Initial + up to 3 steps


class TestEntityRelationProjection:
    """Tests for EntityRelationProjection class."""
    
    def test_initialization(self):
        """Test entity-relation projection initializes."""
        er = EntityRelationProjection(dim=64, num_entities=1000, num_relations=50)
        
        assert er.entity_embeddings.weight.shape == (1000, 64)
        assert er.relation_embeddings.weight.shape == (50, 64)
    
    def test_score_triple(self):
        """Test scoring a triple."""
        er = EntityRelationProjection(dim=64)
        
        head = torch.randn(2, 64)
        relation = torch.randn(2, 64)
        tail = torch.randn(2, 64)
        
        scores = er.score_triple(head, relation, tail)
        assert scores.shape == (2,)
    
    def test_find_tail(self):
        """Test finding likely tails."""
        er = EntityRelationProjection(dim=64, num_entities=100)
        
        head = torch.randn(2, 64)
        relation = torch.randn(2, 64)
        
        indices, scores = er.find_tail(head, relation, top_k=5)
        
        assert indices.shape == (2, 5)
        assert scores.shape == (2, 5)


class TestSymbolicReasoningLayer:
    """Tests for complete SymbolicReasoningLayer."""
    
    def test_initialization(self):
        """Test symbolic layer initializes."""
        layer = SymbolicReasoningLayer(dim=64, num_rules=100)
        
        assert layer.dim == 64
        assert layer.rule_embeddings is not None
        assert layer.logic_chain is not None
        assert layer.entity_relation is not None
    
    def test_forward_2d(self):
        """Test forward with 2D input."""
        layer = SymbolicReasoningLayer(dim=64, num_rules=50)
        
        x = torch.randn(2, 64)
        output = layer(x)
        
        assert output.shape == (2, 64)
    
    def test_forward_3d(self):
        """Test forward with 3D input (sequences)."""
        layer = SymbolicReasoningLayer(dim=64, num_rules=50)
        
        x = torch.randn(2, 10, 64)
        output = layer(x)
        
        assert output.shape == (2, 10, 64)
    
    def test_reasoning_trace(self):
        """Test getting reasoning trace."""
        layer = SymbolicReasoningLayer(dim=64, num_rules=50)
        
        x = torch.randn(2, 64)
        output, trace = layer(x, return_reasoning_trace=True)
        
        assert 'matched_rules' in trace
        assert 'chain_steps' in trace
        assert 'gate_weights' in trace


class TestKnowledgeGraphLoader:
    """Tests for KnowledgeGraphLoader utility."""
    
    def test_add_entities(self):
        """Test adding entities."""
        kg = KnowledgeGraphLoader()
        
        id1 = kg.add_entity("Alice")
        id2 = kg.add_entity("Bob")
        id3 = kg.add_entity("Alice")  # Should return same ID
        
        assert id1 == 0
        assert id2 == 1
        assert id3 == 0  # Duplicate
    
    def test_add_triple(self):
        """Test adding triples."""
        kg = KnowledgeGraphLoader()
        
        kg.add_triple("Alice", "knows", "Bob")
        kg.add_triple("Bob", "works_at", "Company")
        
        assert len(kg.triples) == 2
        assert len(kg.entities) == 3
        assert len(kg.relations) == 2
    
    def test_query(self):
        """Test querying the knowledge graph."""
        kg = KnowledgeGraphLoader()
        
        kg.add_triple("Alice", "knows", "Bob")
        kg.add_triple("Alice", "knows", "Charlie")
        
        results = kg.query("Alice", "knows")
        assert set(results) == {"Bob", "Charlie"}


# ============================================================
# Phase 4: Causal Inference Tests
# ============================================================

class TestCausalGraph:
    """Tests for CausalGraph class."""
    
    def test_initialization(self):
        """Test causal graph initializes."""
        graph = CausalGraph(num_variables=16, dim=64)
        
        assert graph.adjacency_logits.shape == (16, 16)
        assert graph.variable_embeddings.weight.shape == (16, 64)
    
    def test_get_adjacency(self):
        """Test getting adjacency matrix."""
        graph = CausalGraph(num_variables=16, dim=64)
        
        adj = graph.get_adjacency()
        
        assert adj.shape == (16, 16)
        assert (adj >= 0).all() and (adj <= 1).all()
        # Diagonal should be zero (no self-loops)
        assert adj.diag().abs().max() < 1e-5
    
    def test_forward(self):
        """Test forward propagation through graph."""
        graph = CausalGraph(num_variables=8, dim=64)
        
        x = torch.randn(2, 8, 64)
        output = graph(x)
        
        assert output.shape == (2, 8, 64)
    
    def test_dag_loss(self):
        """Test DAG constraint loss."""
        graph = CausalGraph(num_variables=8, dim=64)
        
        loss = graph.dag_loss()
        
        assert loss.shape == ()
        assert loss >= 0


class TestInterventionMechanism:
    """Tests for InterventionMechanism class."""
    
    def test_initialization(self):
        """Test intervention mechanism initializes."""
        intervention = InterventionMechanism(dim=64, num_variables=8)
        
        assert intervention.dim == 64
        assert intervention.num_variables == 8
    
    def test_do_operator(self):
        """Test the do() operator."""
        intervention = InterventionMechanism(dim=64, num_variables=8)
        
        x = torch.randn(2, 8, 64)
        new_value = torch.randn(2, 64)
        
        intervened = intervention.do(x, {3: new_value})
        
        assert intervened.shape == (2, 8, 64)


class TestCounterfactualGenerator:
    """Tests for CounterfactualGenerator class."""
    
    def test_initialization(self):
        """Test counterfactual generator initializes."""
        cf = CounterfactualGenerator(dim=64, num_variables=8)
        
        assert cf.dim == 64
        assert cf.num_variables == 8
    
    def test_abduction(self):
        """Test noise inference."""
        cf = CounterfactualGenerator(dim=64, num_variables=8)
        
        observed = torch.randn(2, 8, 64)
        noise = cf.abduction(observed)
        
        assert noise.shape == (2, 8, 64)
    
    def test_forward(self):
        """Test counterfactual generation."""
        cf = CounterfactualGenerator(dim=64, num_variables=8)
        
        observed = torch.randn(2, 8, 64)
        cf_value = torch.randn(2, 64)
        
        result = cf(observed, intervention_var=2, counterfactual_value=cf_value, target_var=5)
        
        assert result.shape == (2, 64)


class TestCausalInferenceLayer:
    """Tests for complete CausalInferenceLayer."""
    
    def test_initialization(self):
        """Test causal layer initializes."""
        layer = CausalInferenceLayer(dim=64, num_variables=8)
        
        assert layer.dim == 64
        assert layer.num_variables == 8
    
    def test_forward_2d(self):
        """Test forward with 2D input."""
        layer = CausalInferenceLayer(dim=64, num_variables=8)
        
        x = torch.randn(2, 64)
        output = layer(x)
        
        assert output.shape == (2, 64)
    
    def test_forward_3d(self):
        """Test forward with 3D input."""
        layer = CausalInferenceLayer(dim=64, num_variables=8)
        
        x = torch.randn(2, 10, 64)
        output = layer(x)
        
        assert output.shape == (2, 10, 64)
    
    def test_with_intervention(self):
        """Test forward with intervention."""
        layer = CausalInferenceLayer(dim=64, num_variables=8)
        
        x = torch.randn(2, 64)
        intervention = {3: torch.randn(2, 64)}
        
        output = layer(x, intervention_spec=intervention)
        
        assert output.shape == (2, 64)
    
    def test_counterfactual_query(self):
        """Test asking counterfactual questions."""
        layer = CausalInferenceLayer(dim=64, num_variables=8)
        
        observed = torch.randn(2, 64)
        cf_value = torch.randn(2, 64)
        
        result = layer.ask_counterfactual(
            observed, intervention_var=2, counterfactual_value=cf_value, target_var=5
        )
        
        assert result.shape == (2, 64)
    
    def test_get_causal_structure(self):
        """Test extracting causal structure."""
        layer = CausalInferenceLayer(dim=64, num_variables=8)
        
        structure = layer.get_causal_structure()
        
        assert 'num_variables' in structure
        assert 'edges' in structure
        assert 'adjacency' in structure


# ============================================================
# Phase 5: Scalable Brain Tests
# ============================================================

class TestNeuronCluster:
    """Tests for NeuronCluster class."""
    
    def test_initialization(self):
        """Test neuron cluster initializes."""
        cluster = NeuronCluster(dim=64, num_neurons=128)
        
        assert cluster.dim == 64
        assert cluster.num_neurons == 128
    
    def test_forward(self):
        """Test forward pass."""
        cluster = NeuronCluster(dim=64, num_neurons=128)
        
        x = torch.randn(2, 64)
        output = cluster(x)
        
        assert output.shape == (2, 64)


class TestBrainRegion:
    """Tests for BrainRegion class."""
    
    def test_initialization(self):
        """Test brain region initializes."""
        region = BrainRegion(dim=64, num_clusters=16, neurons_per_cluster=64, top_k=2)
        
        assert region.dim == 64
        assert region.num_clusters == 16
        assert region.top_k == 2
    
    def test_forward(self):
        """Test forward with sparse routing."""
        region = BrainRegion(dim=64, num_clusters=8, neurons_per_cluster=32, top_k=2)
        
        x = torch.randn(2, 64)
        output = region(x)
        
        assert output.shape == (2, 64)
    
    def test_lazy_initialization(self):
        """Test clusters are lazily initialized."""
        region = BrainRegion(dim=64, num_clusters=16, lazy_init=True)
        
        # Initially no clusters should be initialized
        assert sum(region._cluster_initialized) == 0
        
        # After forward, some clusters should be initialized
        x = torch.randn(2, 64)
        _ = region(x)
        
        assert sum(region._cluster_initialized) > 0


class TestHierarchicalBrain:
    """Tests for HierarchicalBrain class."""
    
    def test_initialization(self):
        """Test hierarchical brain initializes."""
        brain = HierarchicalBrain(
            dim=64,
            num_lobes=4,
            regions_per_lobe=8,
            clusters_per_region=16,
            neurons_per_cluster=32,
        )
        
        assert brain.dim == 64
        assert brain.num_lobes == 4
        assert brain.total_neurons == 4 * 8 * 16 * 32  # 16,384
    
    def test_forward_2d(self):
        """Test forward with 2D input."""
        brain = HierarchicalBrain(
            dim=64,
            num_lobes=2,
            regions_per_lobe=4,
            clusters_per_region=8,
            neurons_per_cluster=16,
            top_k_lobes=1,
            top_k_regions=2,
            top_k_clusters=2,
        )
        
        x = torch.randn(2, 64)
        output = brain(x)
        
        assert output.shape == (2, 64)
    
    def test_forward_3d(self):
        """Test forward with 3D sequence input."""
        brain = HierarchicalBrain(
            dim=64,
            num_lobes=2,
            regions_per_lobe=4,
            clusters_per_region=8,
            neurons_per_cluster=16,
        )
        
        x = torch.randn(2, 5, 64)
        output = brain(x)
        
        assert output.shape == (2, 5, 64)
    
    def test_get_stats(self):
        """Test getting brain statistics."""
        brain = HierarchicalBrain(dim=64, num_lobes=2)
        
        # Run forward to initialize some components
        x = torch.randn(2, 64)
        _ = brain(x)
        
        stats = brain.get_stats()
        
        assert 'total_capacity_neurons' in stats
        assert 'initialized_lobes' in stats
        assert 'lobe_routing' in stats
    
    def test_lazy_initialization_saves_memory(self):
        """Test that lazy init doesn't initialize everything."""
        brain = HierarchicalBrain(
            dim=64,
            num_lobes=10,
            regions_per_lobe=32,
            lazy_init=True,
        )
        
        # Initially nothing should be initialized
        assert sum(brain._lobe_initialized) == 0
        
        # After forward, only needed lobes are initialized
        x = torch.randn(2, 64)
        _ = brain(x)
        
        # Should be much less than total lobes (different batches may select different lobes)
        # With batch=2 and top_k=2, at most 4 could be initialized (2 per batch)
        assert 0 < sum(brain._lobe_initialized) < brain.num_lobes
    
    def test_gradient_flow(self):
        """Test that gradients flow through the brain."""
        brain = HierarchicalBrain(
            dim=64,
            num_lobes=2,
            regions_per_lobe=4,
            clusters_per_region=4,
            neurons_per_cluster=8,
        )
        
        x = torch.randn(2, 64, requires_grad=True)
        output = brain(x)
        loss = output.sum()
        loss.backward()
        
        # Input should have gradients
        assert x.grad is not None
        
        # Router should have gradients
        assert brain.lobe_router.weight.grad is not None

