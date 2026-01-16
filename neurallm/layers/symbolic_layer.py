from __future__ import annotations

"""
Symbolic Reasoning Layer for Neuro-Symbolic AI.

Combines neural embeddings with symbolic knowledge:
1. Rule embeddings - Learnable representations of logical rules
2. Logic chain attention - Follow reasoning chains (A→B→C)
3. Entity-relation projections - Knowledge graph integration
4. Symbolic grounding - Connect neural outputs to symbols

This enables structured reasoning beyond pattern matching.

Reference: Neural Theorem Provers (Rocktäschel & Riedel, 2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, List, Tuple
import math


class RuleEmbedding(nn.Module):
    """
    Learnable embeddings for logical rules.
    
    Each rule is represented as a vector that can be
    matched against neural activations to detect when
    a rule should be applied.
    
    Args:
        num_rules: Number of rules in the knowledge base
        dim: Embedding dimension
        num_predicates: Number of unique predicates/relations
        
    Example rules:
        - "If X is_a Animal and Animal has_feature Breathing, then X has_feature Breathing"
        - "If A implies B and B implies C, then A implies C" (transitivity)
    """
    
    def __init__(
        self,
        num_rules: int = 1000,
        dim: int = 512,
        num_predicates: int = 100,
    ):
        super().__init__()
        self.num_rules = num_rules
        self.dim = dim
        self.num_predicates = num_predicates
        
        # Rule embeddings: each rule has a condition and conclusion
        self.rule_conditions = nn.Embedding(num_rules, dim)
        self.rule_conclusions = nn.Embedding(num_rules, dim)
        
        # Rule confidence/strength (learnable prior)
        self.rule_confidence = nn.Parameter(torch.ones(num_rules) * 0.5)
        
        # Predicate embeddings for entity-relation triples
        self.predicate_embeddings = nn.Embedding(num_predicates, dim)
        
        # Rule composition: combine multiple rule parts
        self.rule_composer = nn.Linear(dim * 2, dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.rule_conditions.weight, std=0.02)
        nn.init.normal_(self.rule_conclusions.weight, std=0.02)
        nn.init.normal_(self.predicate_embeddings.weight, std=0.02)
    
    def get_rule(self, rule_idx: int) -> Tuple[Tensor, Tensor, float]:
        """Get a specific rule's condition, conclusion, and confidence."""
        condition = self.rule_conditions.weight[rule_idx]
        conclusion = self.rule_conclusions.weight[rule_idx]
        confidence = torch.sigmoid(self.rule_confidence[rule_idx]).item()
        return condition, conclusion, confidence
    
    def match_conditions(self, query: Tensor, top_k: int = 10) -> Tuple[Tensor, Tensor]:
        """
        Find rules whose conditions match the query.
        
        Args:
            query: Query vector (batch, dim)
            top_k: Number of top matching rules
            
        Returns:
            (rule_indices, match_scores)
        """
        # Compute similarity to all rule conditions
        query_norm = F.normalize(query, dim=-1)
        conditions_norm = F.normalize(self.rule_conditions.weight, dim=-1)
        
        scores = torch.matmul(query_norm, conditions_norm.T)  # (batch, num_rules)
        
        # Apply rule confidence as prior
        confidence = torch.sigmoid(self.rule_confidence)
        scores = scores * confidence
        
        # Top-k matching rules
        top_scores, top_indices = scores.topk(top_k, dim=-1)
        
        return top_indices, top_scores
    
    def apply_rules(self, query: Tensor, rule_indices: Tensor) -> Tensor:
        """
        Apply selected rules to derive conclusions.
        
        Args:
            query: Input query (batch, dim)
            rule_indices: Which rules to apply (batch, k)
            
        Returns:
            Derived conclusions (batch, k, dim)
        """
        # Get conclusions for selected rules
        conclusions = self.rule_conclusions(rule_indices)  # (batch, k, dim)
        
        # Compose query with conclusion
        query_expanded = query.unsqueeze(1).expand(-1, rule_indices.shape[1], -1)
        composed = torch.cat([query_expanded, conclusions], dim=-1)
        derived = self.rule_composer(composed)
        
        return derived


class LogicChainAttention(nn.Module):
    """
    Attention mechanism for following logical chains.
    
    Implements multi-hop reasoning:
    A → B → C → D
    
    At each step, attends to possible next steps in reasoning.
    
    Args:
        dim: Hidden dimension
        num_heads: Number of attention heads
        max_chain_length: Maximum reasoning steps
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        max_chain_length: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.max_chain_length = max_chain_length
        self.head_dim = dim // num_heads
        
        # Projections for chain attention
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        # Step embedding: encode which step in the chain
        self.step_embedding = nn.Embedding(max_chain_length, dim)
        
        # Chain gate: decide when to stop reasoning
        self.chain_gate = nn.Linear(dim, 1)
        
        # Chain memory: accumulate reasoning results
        self.chain_memory = nn.GRU(dim, dim, batch_first=True)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)
    
    def forward(
        self,
        query: Tensor,
        knowledge_base: Tensor,
        max_steps: Optional[int] = None,
    ) -> Tuple[Tensor, List[Tensor]]:
        """
        Follow a logical chain from query through knowledge base.
        
        Args:
            query: Starting point (batch, dim)
            knowledge_base: Available facts/rules (batch, num_facts, dim)
            max_steps: Override max chain length
            
        Returns:
            (final_conclusion, chain_steps) - Result and intermediate steps
        """
        batch_size = query.shape[0]
        max_steps = max_steps or self.max_chain_length
        
        # Initialize chain state
        current = query.unsqueeze(1)  # (batch, 1, dim)
        chain_steps = [query]
        hidden = None
        
        for step in range(max_steps):
            # Add step embedding
            step_emb = self.step_embedding.weight[step]
            current_with_step = current + step_emb
            
            # Attention over knowledge base
            q = self.q_proj(current_with_step)
            k = self.k_proj(knowledge_base)
            v = self.v_proj(knowledge_base)
            
            # Multi-head attention
            q = q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
            
            scale = math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) / scale
            attn_weights = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(self.dropout(attn_weights), v)
            
            # Combine heads
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, 1, self.dim)
            attn_out = self.out_proj(attn_out)
            
            # Update chain memory
            attn_out, hidden = self.chain_memory(attn_out, hidden)
            current = self.layer_norm(current + attn_out)
            
            chain_steps.append(current.squeeze(1))
            
            # Check if should stop (learned gate)
            stop_prob = torch.sigmoid(self.chain_gate(current.squeeze(1)))
            if stop_prob.mean() > 0.9:  # High confidence to stop
                break
        
        final = current.squeeze(1)
        return final, chain_steps


class EntityRelationProjection(nn.Module):
    """
    Projects entities and relations for knowledge graph reasoning.
    
    Implements TransE-style scoring:
    head + relation ≈ tail
    
    Args:
        dim: Embedding dimension
        num_entities: Number of entities in knowledge graph
        num_relations: Number of relation types
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_entities: int = 10000,
        num_relations: int = 100,
    ):
        super().__init__()
        self.dim = dim
        self.num_entities = num_entities
        self.num_relations = num_relations
        
        # Entity embeddings
        self.entity_embeddings = nn.Embedding(num_entities, dim)
        
        # Relation embeddings (as translations)
        self.relation_embeddings = nn.Embedding(num_relations, dim)
        
        # Projection matrices for relations (RotatE-style)
        self.relation_rotation = nn.Embedding(num_relations, dim)
        
        # Neural projection for arbitrary vectors
        self.entity_proj = nn.Linear(dim, dim)
        self.relation_proj = nn.Linear(dim, dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.entity_embeddings.weight, std=0.02)
        nn.init.normal_(self.relation_embeddings.weight, std=0.02)
        # Initialize rotation as identity-like
        nn.init.ones_(self.relation_rotation.weight)
    
    def score_triple(
        self,
        head: Tensor,
        relation: Tensor,
        tail: Tensor,
    ) -> Tensor:
        """
        Score a (head, relation, tail) triple.
        
        Higher score = more likely to be true.
        
        Args:
            head: Head entity embedding (batch, dim)
            relation: Relation embedding (batch, dim)
            tail: Tail entity embedding (batch, dim)
            
        Returns:
            Scores (batch,)
        """
        # TransE: head + relation ≈ tail
        predicted_tail = head + relation
        
        # Negative L1 distance (higher = more similar)
        distance = torch.abs(predicted_tail - tail).sum(dim=-1)
        score = -distance
        
        return score
    
    def find_tail(
        self,
        head: Tensor,
        relation: Tensor,
        candidates: Optional[Tensor] = None,
        top_k: int = 10,
    ) -> Tuple[Tensor, Tensor]:
        """
        Given head and relation, find likely tails.
        
        Args:
            head: Head entity (batch, dim)
            relation: Relation (batch, dim)
            candidates: Candidate tails (num_candidates, dim), defaults to all entities
            top_k: Number of top candidates to return
            
        Returns:
            (tail_indices, scores)
        """
        if candidates is None:
            candidates = self.entity_embeddings.weight  # (num_entities, dim)
        
        # Predict tail
        predicted_tail = head + relation  # (batch, dim)
        
        # Score all candidates
        # (batch, dim) @ (dim, num_candidates) -> (batch, num_candidates)
        predicted_norm = F.normalize(predicted_tail, dim=-1)
        candidates_norm = F.normalize(candidates, dim=-1)
        
        scores = torch.matmul(predicted_norm, candidates_norm.T)
        
        top_scores, top_indices = scores.topk(top_k, dim=-1)
        
        return top_indices, top_scores
    
    def forward(
        self,
        query: Tensor,
        relation_query: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Project query through entity-relation space.
        
        Args:
            query: Input query (batch, dim)
            relation_query: Optional relation to apply (batch, dim)
            
        Returns:
            Projected output (batch, dim)
        """
        # Project query as entity
        entity = self.entity_proj(query)
        
        if relation_query is not None:
            # Apply relation transformation
            relation = self.relation_proj(relation_query)
            entity = entity + relation
        
        return entity


class SymbolicReasoningLayer(nn.Module):
    """
    Complete symbolic reasoning layer combining all components.
    
    Integrates:
    - Rule matching and application
    - Multi-hop logic chain following
    - Entity-relation knowledge graph reasoning
    
    Args:
        dim: Hidden dimension
        num_rules: Number of logical rules
        num_entities: Number of entities
        num_relations: Number of relations
        max_chain_length: Maximum reasoning hops
        num_heads: Attention heads
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_rules: int = 1000,
        num_entities: int = 10000,
        num_relations: int = 100,
        max_chain_length: int = 5,
        num_heads: int = 8,
    ):
        super().__init__()
        self.dim = dim
        
        # Component modules
        self.rule_embeddings = RuleEmbedding(
            num_rules=num_rules,
            dim=dim,
            num_predicates=num_relations,
        )
        
        self.logic_chain = LogicChainAttention(
            dim=dim,
            num_heads=num_heads,
            max_chain_length=max_chain_length,
        )
        
        self.entity_relation = EntityRelationProjection(
            dim=dim,
            num_entities=num_entities,
            num_relations=num_relations,
        )
        
        # Integration layers
        self.query_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim * 3, dim)
        
        # Mode gate: balance neural vs symbolic reasoning
        self.reasoning_gate = nn.Linear(dim, 3)  # [rule, chain, entity]
        
        self.layer_norm = nn.LayerNorm(dim)
    
    def forward(
        self,
        x: Tensor,
        knowledge_base: Optional[Tensor] = None,
        return_reasoning_trace: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict]:
        """
        Apply symbolic reasoning to input.
        
        Args:
            x: Input tensor (batch, dim) or (batch, seq, dim)
            knowledge_base: External knowledge (batch, num_facts, dim)
            return_reasoning_trace: If True, return intermediate steps
            
        Returns:
            Reasoned output, optionally with trace
        """
        # Handle 3D input
        original_shape = x.shape
        if x.dim() == 3:
            batch, seq, dim = x.shape
            x = x.view(-1, dim)
        else:
            batch = x.shape[0]
            seq = None
        
        # Project query
        query = self.query_proj(x)
        
        # 1. Rule-based reasoning
        rule_indices, rule_scores = self.rule_embeddings.match_conditions(query, top_k=5)
        rule_output = self.rule_embeddings.apply_rules(query, rule_indices)
        rule_output = (rule_output * rule_scores.unsqueeze(-1)).sum(dim=1)  # Weighted sum
        
        # 2. Logic chain reasoning
        if knowledge_base is None:
            # Use rule conclusions as knowledge base
            knowledge_base = self.rule_embeddings.rule_conclusions.weight.unsqueeze(0)
            knowledge_base = knowledge_base.expand(query.shape[0], -1, -1)
        
        chain_output, chain_steps = self.logic_chain(query, knowledge_base)
        
        # 3. Entity-relation reasoning
        entity_output = self.entity_relation(query)
        
        # Gate: decide which reasoning mode to use
        gate_logits = self.reasoning_gate(query)
        gate_weights = F.softmax(gate_logits, dim=-1)  # (batch, 3)
        
        # Combine reasoning outputs using gates
        weighted_outputs = torch.cat([
            rule_output * gate_weights[:, 0:1],
            chain_output * gate_weights[:, 1:2],
            entity_output * gate_weights[:, 2:3],
        ], dim=-1)
        
        # Final projection with residual
        output = self.output_proj(weighted_outputs)
        output = self.layer_norm(query + output)
        
        # Restore shape
        if seq is not None:
            output = output.view(batch, seq, -1)
        
        if return_reasoning_trace:
            trace = {
                'matched_rules': rule_indices,
                'rule_scores': rule_scores,
                'chain_steps': chain_steps,
                'gate_weights': gate_weights,
            }
            return output, trace
        
        return output
    
    def get_stats(self) -> Dict:
        """Get layer statistics."""
        return {
            'num_rules': self.rule_embeddings.num_rules,
            'num_entities': self.entity_relation.num_entities,
            'num_relations': self.entity_relation.num_relations,
            'max_chain_length': self.logic_chain.max_chain_length,
        }


class KnowledgeGraphLoader:
    """
    Utility for loading and managing knowledge graphs.
    
    Supports:
    - Loading from triples (head, relation, tail)
    - Converting to embeddings
    - Querying the graph
    """
    
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.entities: Dict[str, int] = {}
        self.relations: Dict[str, int] = {}
        self.triples: List[Tuple[int, int, int]] = []
    
    def add_entity(self, name: str) -> int:
        """Add an entity and return its ID."""
        if name not in self.entities:
            self.entities[name] = len(self.entities)
        return self.entities[name]
    
    def add_relation(self, name: str) -> int:
        """Add a relation and return its ID."""
        if name not in self.relations:
            self.relations[name] = len(self.relations)
        return self.relations[name]
    
    def add_triple(self, head: str, relation: str, tail: str):
        """Add a (head, relation, tail) triple."""
        h_id = self.add_entity(head)
        r_id = self.add_relation(relation)
        t_id = self.add_entity(tail)
        self.triples.append((h_id, r_id, t_id))
    
    def load_from_list(self, triples: List[Tuple[str, str, str]]):
        """Load multiple triples."""
        for h, r, t in triples:
            self.add_triple(h, r, t)
    
    def get_triple_tensor(self) -> Tensor:
        """Get triples as tensor."""
        return torch.tensor(self.triples, dtype=torch.long)
    
    def query(self, head: str, relation: str) -> List[str]:
        """Query for tails given head and relation."""
        h_id = self.entities.get(head)
        r_id = self.relations.get(relation)
        
        if h_id is None or r_id is None:
            return []
        
        tails = []
        id_to_entity = {v: k for k, v in self.entities.items()}
        
        for h, r, t in self.triples:
            if h == h_id and r == r_id:
                tails.append(id_to_entity[t])
        
        return tails
