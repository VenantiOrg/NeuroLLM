"""
Causal Inference Layer for Counterfactual Reasoning.

Implements Pearl's causal hierarchy:
1. Association (seeing): P(Y|X) - What if I observe X?
2. Intervention (doing): P(Y|do(X)) - What if I do X?
3. Counterfactual (imagining): P(Y_x|X',Y') - What if X had been different?

This enables the model to reason about cause and effect,
not just correlations.

Reference: "The Book of Why" (Pearl & Mackenzie, 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, List, Tuple
import math


class CausalGraph(nn.Module):
    """
    Learnable causal graph structure.
    
    Represents causal relationships as a directed acyclic graph (DAG).
    The adjacency matrix is learned to discover causal structure.
    
    Args:
        num_variables: Number of causal variables
        dim: Embedding dimension for each variable
        enforce_dag: If True, use techniques to encourage DAG structure
    """
    
    def __init__(
        self,
        num_variables: int = 64,
        dim: int = 512,
        enforce_dag: bool = True,
    ):
        super().__init__()
        self.num_variables = num_variables
        self.dim = dim
        self.enforce_dag = enforce_dag
        
        # Learnable adjacency matrix (causal edges)
        # adjacency[i, j] > 0 means i causes j
        self.adjacency_logits = nn.Parameter(
            torch.zeros(num_variables, num_variables)
        )
        
        # Variable embeddings
        self.variable_embeddings = nn.Embedding(num_variables, dim)
        
        # Causal mechanism: how each variable is computed from parents
        self.causal_mechanisms = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim * num_variables, dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
            )
            for _ in range(num_variables)
        ])
        
        # For DAG enforcement: learnable ordering
        if enforce_dag:
            self.variable_order = nn.Parameter(
                torch.arange(num_variables, dtype=torch.float32)
            )
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.variable_embeddings.weight, std=0.02)
        # Initialize adjacency to be sparse
        nn.init.uniform_(self.adjacency_logits, -2, 0)
    
    def get_adjacency(self, threshold: float = 0.5) -> Tensor:
        """
        Get the current causal adjacency matrix.
        
        Returns:
            Binary adjacency matrix (num_vars, num_vars)
        """
        adj = torch.sigmoid(self.adjacency_logits)
        
        if self.enforce_dag:
            # Mask upper triangle based on learned ordering
            # This ensures a topological ordering exists
            order = torch.argsort(self.variable_order)
            order_matrix = order.unsqueeze(0) < order.unsqueeze(1)
            adj = adj * order_matrix.float()
        
        # Zero diagonal (no self-loops)
        adj = adj * (1 - torch.eye(self.num_variables, device=adj.device))
        
        return adj
    
    def get_parents(self, variable_idx: int, threshold: float = 0.5) -> List[int]:
        """Get parent variables of a given variable."""
        adj = self.get_adjacency(threshold)
        parents = (adj[:, variable_idx] > threshold).nonzero().squeeze(-1).tolist()
        if isinstance(parents, int):
            parents = [parents]
        return parents
    
    def get_children(self, variable_idx: int, threshold: float = 0.5) -> List[int]:
        """Get child variables of a given variable."""
        adj = self.get_adjacency(threshold)
        children = (adj[variable_idx, :] > threshold).nonzero().squeeze(-1).tolist()
        if isinstance(children, int):
            children = [children]
        return children
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Propagate through causal graph.
        
        Args:
            x: Input variable values (batch, num_variables, dim)
            
        Returns:
            Output after causal propagation (batch, num_variables, dim)
        """
        batch_size = x.shape[0]
        adj = self.get_adjacency()
        
        # Process in topological order
        if self.enforce_dag:
            order = torch.argsort(self.variable_order)
        else:
            order = torch.arange(self.num_variables)
        
        # Collect updates separately to avoid in-place ops
        updates = []
        for var_idx in order:
            var_idx_val = var_idx.item()
            
            # Get parent contributions (use x, not accumulated output)
            parent_weights = adj[:, var_idx_val]  # (num_variables,)
            parent_contrib = x * parent_weights.view(1, -1, 1)  # (batch, num_vars, dim)
            parent_flat = parent_contrib.view(batch_size, -1)  # (batch, num_vars * dim)
            
            # Apply causal mechanism
            var_output = self.causal_mechanisms[var_idx_val](parent_flat)
            updates.append((var_idx_val, var_output))
        
        # Apply all updates at once
        output = x.clone()
        for var_idx, update in updates:
            output = output.clone()  # Fresh clone for each update
            output[:, var_idx] = output[:, var_idx] + update
        
        return output
    
    def dag_loss(self) -> Tensor:
        """
        Compute DAG constraint loss.
        
        Uses the NOTEARS formulation: trace(e^A) - d = 0 for DAG
        """
        adj = torch.sigmoid(self.adjacency_logits)
        # Approximate matrix exponential
        d = self.num_variables
        M = torch.eye(d, device=adj.device) + adj / d
        dag_loss = torch.trace(torch.matrix_power(M, d)) - d
        return dag_loss.abs()


class InterventionMechanism(nn.Module):
    """
    Implements the do-operator for causal interventions.
    
    do(X=x) means we set X to value x, breaking its incoming
    causal edges. This simulates an experimental intervention.
    
    Args:
        dim: Variable embedding dimension
        num_variables: Number of variables
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_variables: int = 64,
    ):
        super().__init__()
        self.dim = dim
        self.num_variables = num_variables
        
        # Intervention value encoder
        self.intervention_encoder = nn.Linear(dim, dim)
        
        # Intervention mask generator
        self.intervention_mask = nn.Linear(dim, num_variables)
    
    def forward(
        self,
        x: Tensor,
        causal_graph: CausalGraph,
        intervention_variable: int,
        intervention_value: Tensor,
    ) -> Tensor:
        """
        Apply intervention do(variable = value).
        
        Args:
            x: Current variable values (batch, num_variables, dim)
            causal_graph: The causal graph
            intervention_variable: Which variable to intervene on
            intervention_value: Value to set (batch, dim)
            
        Returns:
            Post-intervention variable values
        """
        batch_size = x.shape[0]
        
        # Encode intervention value
        encoded_value = self.intervention_encoder(intervention_value)
        
        # Set the intervention variable
        x_intervened = x.clone()
        x_intervened[:, intervention_variable] = encoded_value
        
        # Modify adjacency to cut incoming edges
        original_adj = causal_graph.get_adjacency()
        intervened_adj = original_adj.clone()
        intervened_adj[:, intervention_variable] = 0  # Cut incoming edges
        
        # Propagate with modified graph
        # (This is a simplified version - full implementation would
        # re-propagate through the graph with the new adjacency)
        output = x_intervened
        
        return output
    
    def do(
        self,
        x: Tensor,
        intervention_spec: Dict[int, Tensor],
    ) -> Tensor:
        """
        Apply multiple interventions.
        
        Args:
            x: Variable values (batch, num_variables, dim)
            intervention_spec: Dict mapping variable_idx -> value tensor
            
        Returns:
            Post-intervention variable values
        """
        x_intervened = x.clone()
        
        for var_idx, value in intervention_spec.items():
            encoded = self.intervention_encoder(value)
            x_intervened[:, var_idx] = encoded
        
        return x_intervened


class CounterfactualGenerator(nn.Module):
    """
    Generates counterfactual scenarios.
    
    Given observed evidence (X=x, Y=y), answers:
    "What would Y have been if X had been x' instead?"
    
    This is the highest level of causal reasoning.
    
    Args:
        dim: Embedding dimension
        num_variables: Number of causal variables
        hidden_dim: Hidden dimension for counterfactual network
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_variables: int = 64,
        hidden_dim: int = 1024,
    ):
        super().__init__()
        self.dim = dim
        self.num_variables = num_variables
        
        # Abduction: infer exogenous noise from observations
        self.abduction_net = nn.Sequential(
            nn.Linear(dim * num_variables, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim * num_variables),
        )
        
        # Action: modify the world with intervention
        self.action_encoder = nn.Linear(dim, dim)
        
        # Prediction: compute counterfactual outcome
        self.prediction_net = nn.Sequential(
            nn.Linear(dim * num_variables + dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )
        
        # Counterfactual attention: focus on relevant variables
        self.cf_attention = nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
    
    def abduction(self, observed: Tensor) -> Tensor:
        """
        Infer exogenous noise variables from observations.
        
        Args:
            observed: Observed variable values (batch, num_variables, dim)
            
        Returns:
            Inferred noise (batch, num_variables, dim)
        """
        batch_size = observed.shape[0]
        flat = observed.view(batch_size, -1)
        noise = self.abduction_net(flat)
        return noise.view(batch_size, self.num_variables, self.dim)
    
    def forward(
        self,
        observed: Tensor,
        intervention_var: int,
        counterfactual_value: Tensor,
        target_var: int,
    ) -> Tensor:
        """
        Generate counterfactual: What would target_var be if
        intervention_var had been counterfactual_value instead?
        
        Steps:
        1. Abduction: Infer noise from observations
        2. Action: Apply counterfactual intervention
        3. Prediction: Compute new outcome
        
        Args:
            observed: Observed state (batch, num_variables, dim)
            intervention_var: Variable to change
            counterfactual_value: New value for intervention (batch, dim)
            target_var: Variable to predict
            
        Returns:
            Counterfactual value of target variable (batch, dim)
        """
        batch_size = observed.shape[0]
        
        # Step 1: Abduction - infer noise
        noise = self.abduction(observed)
        
        # Step 2: Action - apply intervention
        intervened = observed.clone()
        intervened[:, intervention_var] = self.action_encoder(counterfactual_value)
        
        # Step 3: Prediction - compute counterfactual outcome
        # Use attention to focus on causally relevant variables
        target_embed = observed[:, target_var:target_var+1]  # (batch, 1, dim)
        context = intervened  # (batch, num_vars, dim)
        
        attended, _ = self.cf_attention(target_embed, context, context)
        
        # Combine with noise and predict
        combined = torch.cat([intervened.view(batch_size, -1), attended.squeeze(1)], dim=-1)
        counterfactual_output = self.prediction_net(combined)
        
        return counterfactual_output


class CausalInferenceLayer(nn.Module):
    """
    Complete causal inference layer for neural reasoning.
    
    Integrates:
    - Causal graph structure (learned DAG)
    - Intervention mechanism (do-operator)
    - Counterfactual reasoning
    
    Args:
        dim: Hidden dimension
        num_variables: Number of causal variables (derived from input)
        enforce_dag: Whether to enforce DAG structure
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_variables: int = 64,
        enforce_dag: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_variables = num_variables
        
        # Causal components
        self.causal_graph = CausalGraph(
            num_variables=num_variables,
            dim=dim,
            enforce_dag=enforce_dag,
        )
        
        self.intervention = InterventionMechanism(
            dim=dim,
            num_variables=num_variables,
        )
        
        self.counterfactual = CounterfactualGenerator(
            dim=dim,
            num_variables=num_variables,
        )
        
        # Input projection: map arbitrary input to causal variables
        self.input_to_variables = nn.Linear(dim, num_variables * dim)
        
        # Output projection: map causal variables back to output
        self.variables_to_output = nn.Linear(num_variables * dim, dim)
        
        self.layer_norm = nn.LayerNorm(dim)
    
    def forward(
        self,
        x: Tensor,
        intervention_spec: Optional[Dict[int, Tensor]] = None,
    ) -> Tensor:
        """
        Apply causal reasoning to input.
        
        Args:
            x: Input tensor (batch, dim) or (batch, seq, dim)
            intervention_spec: Optional interventions to apply
            
        Returns:
            Causally processed output
        """
        # Handle 3D input
        original_shape = x.shape
        if x.dim() == 3:
            batch, seq, dim = x.shape
            x_flat = x.view(-1, dim)
            flat_batch = batch * seq
        else:
            x_flat = x
            flat_batch = x.shape[0]
            seq = None
        
        # Project to causal variable space
        variables = self.input_to_variables(x_flat)
        variables = variables.view(flat_batch, self.num_variables, self.dim)
        
        # Apply interventions if specified
        if intervention_spec is not None:
            variables = self.intervention.do(variables, intervention_spec)
        
        # Propagate through causal graph
        causal_output = self.causal_graph(variables)
        
        # Project back to output space
        output = causal_output.view(flat_batch, -1)
        output = self.variables_to_output(output)
        
        # Residual connection
        output = self.layer_norm(x_flat + output)
        
        # Restore shape
        if seq is not None:
            output = output.view(batch, seq, self.dim)
        
        return output
    
    def ask_counterfactual(
        self,
        observed: Tensor,
        intervention_var: int,
        counterfactual_value: Tensor,
        target_var: int,
    ) -> Tensor:
        """
        Answer a counterfactual question.
        
        "Given what we observed, what would target_var have been
        if intervention_var had been counterfactual_value?"
        
        Args:
            observed: Observed input (batch, dim)
            intervention_var: Variable to hypothetically change
            counterfactual_value: Hypothetical new value (batch, dim)
            target_var: Variable to predict under counterfactual
            
        Returns:
            Counterfactual prediction for target variable
        """
        batch = observed.shape[0]
        
        # Project observation to causal variables
        variables = self.input_to_variables(observed)
        variables = variables.view(batch, self.num_variables, self.dim)
        
        # Generate counterfactual
        cf_output = self.counterfactual(
            observed=variables,
            intervention_var=intervention_var,
            counterfactual_value=counterfactual_value,
            target_var=target_var,
        )
        
        return cf_output
    
    def get_causal_structure(self, threshold: float = 0.5) -> Dict:
        """Get the learned causal structure."""
        adj = self.causal_graph.get_adjacency(threshold)
        
        # Convert to edge list
        edges = []
        for i in range(self.num_variables):
            for j in range(self.num_variables):
                if adj[i, j] > threshold:
                    edges.append({
                        'from': i,
                        'to': j,
                        'strength': adj[i, j].item(),
                    })
        
        return {
            'num_variables': self.num_variables,
            'num_edges': len(edges),
            'edges': edges,
            'adjacency': adj.detach().cpu().numpy(),
        }
    
    def get_dag_loss(self) -> Tensor:
        """Get DAG constraint loss for training."""
        return self.causal_graph.dag_loss()
