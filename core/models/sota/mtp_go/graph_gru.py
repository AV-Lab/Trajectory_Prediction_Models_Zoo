#!/usr/bin/env python3
"""Official-style dense Graph-GRU layers used by MTP-GO."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_softmax(logits, mask, dim):
    """Apply a numerically safe softmax over masked values.

    Args:
        logits: Unnormalized scores.
        mask: Boolean mask broadcastable to ``logits``.
        dim: Softmax dimension.

    Returns:
        Masked probabilities with zero rows for empty neighborhoods.
    """
    masked = logits.masked_fill(~mask, -torch.inf)
    probabilities = torch.softmax(masked, dim=dim)
    return torch.where(mask, probabilities, torch.zeros_like(probabilities)).nan_to_num()


class DenseGraphLayer(nn.Module):
    """Dense equivalent of an official MTP-GO PyG graph layer."""

    def __init__(
        self,
        input_dim,
        output_dim,
        layer_type,
        num_heads,
        concatenate_heads,
        use_edge_features,
        bias,
        negative_slope,
    ):
        """Initialize one GraphConv, GCN, GAT, or GAT+ layer.

        Args:
            input_dim: Input node dimension.
            output_dim: Per-head output dimension.
            layer_type: ``graphconv``, ``gcn``, ``gat``, or ``gat_plus``.
            num_heads: Number of attention heads.
            concatenate_heads: Whether attention heads are concatenated.
            use_edge_features: Whether learned Gaussian distance features are used.
            bias: Whether the layer has an output bias.
            negative_slope: GATv2 leaky-ReLU slope.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.layer_type = str(layer_type)
        self.num_heads = int(num_heads)
        self.concatenate_heads = bool(concatenate_heads)
        self.use_edge_features = bool(use_edge_features)
        self.negative_slope = float(negative_slope)
        self._validate_parameters()
        self.attention = self.layer_type in {"gat", "gat_plus"}
        if self.attention:
            projection_dim = self.num_heads * self.output_dim
            self.source_projection = nn.Linear(
                self.input_dim, projection_dim, bias=False
            )
            self.receiver_projection = nn.Linear(
                self.input_dim, projection_dim, bias=False
            )
            self.attention_vector = nn.Parameter(
                torch.empty(self.num_heads, self.output_dim)
            )
            self.edge_projection = (
                nn.Linear(1, projection_dim, bias=False)
                if self.use_edge_features
                else None
            )
            self.root_projection = (
                nn.Linear(
                    self.input_dim,
                    projection_dim if self.concatenate_heads else self.output_dim,
                    bias=bias,
                )
                if self.layer_type == "gat_plus"
                else None
            )
            final_dim = (
                projection_dim if self.concatenate_heads else self.output_dim
            )
            self.bias = (
                nn.Parameter(torch.zeros(final_dim))
                if bias and self.layer_type != "gat_plus"
                else None
            )
        elif self.layer_type == "graphconv":
            self.root_projection = nn.Linear(
                self.input_dim, self.output_dim, bias=bias
            )
            self.neighbor_projection = nn.Linear(
                self.input_dim, self.output_dim, bias=False
            )
        else:
            self.node_projection = nn.Linear(
                self.input_dim, self.output_dim, bias=bias
            )
        self.log_edge_bandwidth = (
            nn.Parameter(torch.log(torch.tensor(20.0)))
            if self.use_edge_features
            else None
        )
        self.reset_parameters()

    @property
    def returned_dim(self):
        """Return the output feature dimension.

        Args:
            None.

        Returns:
            Integer output feature dimension.
        """
        if self.attention and self.concatenate_heads:
            return self.output_dim * self.num_heads
        return self.output_dim

    def _validate_parameters(self):
        """Validate graph-layer parameters.

        Args:
            None.

        Returns:
            None.
        """
        if min(self.input_dim, self.output_dim, self.num_heads) <= 0:
            raise ValueError("Graph-layer dimensions must be positive.")
        if self.layer_type not in {"graphconv", "gcn", "gat", "gat_plus"}:
            raise ValueError(f"Unsupported MTP-GO graph layer: {self.layer_type}.")
        if self.negative_slope <= 0.0:
            raise ValueError("negative_slope must be positive.")

    def reset_parameters(self):
        """Initialize attention parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.attention:
            nn.init.xavier_uniform_(self.attention_vector)

    def _edge_values(self, distances):
        """Transform distances with the learned Gaussian kernel.

        Args:
            distances: Pairwise distances shaped ``[B,N,N]``.

        Returns:
            Edge values shaped ``[B,N,N]`` or ones when disabled.
        """
        if not self.use_edge_features:
            return torch.ones_like(distances)
        bandwidth = torch.exp(self.log_edge_bandwidth)
        return torch.exp(-torch.square(distances / bandwidth))

    def _attention_forward(self, nodes, adjacency, distances):
        """Apply dense GATv2 or GAT+ aggregation.

        Args:
            nodes: Node features shaped ``[B,N,C]``.
            adjacency: Receiver/source adjacency shaped ``[B,N,N]``.
            distances: Pairwise distances shaped ``[B,N,N]``.

        Returns:
            Updated node features shaped ``[B,N,C_out]``.
        """
        batch_size, num_nodes, _ = nodes.shape
        source = self.source_projection(nodes).view(
            batch_size, num_nodes, self.num_heads, self.output_dim
        )
        receiver = self.receiver_projection(nodes).view(
            batch_size, num_nodes, self.num_heads, self.output_dim
        )
        pair = receiver.unsqueeze(2) + source.unsqueeze(1)
        if self.edge_projection is not None:
            edge_values = self._edge_values(distances).unsqueeze(-1)
            edge_embedding = self.edge_projection(edge_values).view(
                batch_size,
                num_nodes,
                num_nodes,
                self.num_heads,
                self.output_dim,
            )
            pair = pair + edge_embedding
        pair = F.leaky_relu(pair, negative_slope=self.negative_slope)
        logits = (pair * self.attention_vector).sum(dim=-1)
        mask = adjacency.unsqueeze(-1).expand_as(logits)
        weights = _masked_softmax(logits, mask, dim=2)
        messages = source.unsqueeze(1) * weights.unsqueeze(-1)
        output = messages.sum(dim=2)
        if self.concatenate_heads:
            output = output.reshape(batch_size, num_nodes, -1)
        else:
            output = output.mean(dim=2)
        if self.root_projection is not None:
            output = output + self.root_projection(nodes)
        if self.bias is not None:
            output = output + self.bias
        return output

    def forward(self, nodes, adjacency, distances=None):
        """Apply one dense graph layer.

        Args:
            nodes: Node features shaped ``[B,N,C]``.
            adjacency: Receiver/source adjacency shaped ``[B,N,N]``.
            distances: Pairwise distances shaped ``[B,N,N]`` or ``None``.

        Returns:
            Updated node features shaped ``[B,N,C_out]``.
        """
        if distances is None:
            distances = nodes.new_zeros(adjacency.shape)
        if self.attention:
            return self._attention_forward(nodes, adjacency, distances)

        edge_values = self._edge_values(distances) * adjacency.to(nodes.dtype)
        if self.layer_type == "graphconv":
            source = self.neighbor_projection(nodes).unsqueeze(1)
            neighbor_sum = (source * edge_values.unsqueeze(-1)).sum(dim=2)
            degree = adjacency.sum(dim=2, keepdim=True).clamp_min(1)
            return self.root_projection(nodes) + neighbor_sum / degree

        degree = edge_values.sum(dim=2).clamp_min(1e-12)
        normalization = edge_values / torch.sqrt(
            degree.unsqueeze(-1) * degree.unsqueeze(-2)
        )
        projected = self.node_projection(nodes).unsqueeze(1)
        return (projected * normalization.unsqueeze(-1)).sum(dim=2)


class GraphNetwork(nn.Module):
    """Stack official-style graph layers with intermediate ELU activations."""

    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        num_layers,
        layer_type,
        num_heads,
        use_edge_features,
        negative_slope,
    ):
        """Initialize a graph-layer stack.

        Args:
            input_dim: Input node dimension.
            output_dim: Final node dimension.
            hidden_dim: Intermediate per-head dimension.
            num_layers: Number of graph layers.
            layer_type: Graph layer family.
            num_heads: Attention heads.
            use_edge_features: Whether distance features are enabled.
            negative_slope: Attention leaky-ReLU slope.

        Returns:
            None.
        """
        super().__init__()
        self.layers = nn.ModuleList()
        current_dim = int(input_dim)
        for layer_index in range(int(num_layers)):
            final = layer_index == int(num_layers) - 1
            layer = DenseGraphLayer(
                input_dim=current_dim,
                output_dim=int(output_dim) if final else int(hidden_dim),
                layer_type=layer_type,
                num_heads=num_heads,
                concatenate_heads=not final,
                use_edge_features=use_edge_features,
                bias=not final,
                negative_slope=negative_slope,
            )
            self.layers.append(layer)
            current_dim = layer.returned_dim

    def forward(self, nodes, adjacency, distances=None):
        """Apply the graph stack.

        Args:
            nodes: Node features shaped ``[B,N,C]``.
            adjacency: Receiver/source adjacency shaped ``[B,N,N]``.
            distances: Pairwise distances or ``None``.

        Returns:
            Updated node features.
        """
        output = nodes
        for index, layer in enumerate(self.layers):
            output = layer(output, adjacency, distances)
            if index + 1 < len(self.layers):
                output = F.elu(output)
        return output


class GraphGRUCell(nn.Module):
    """GRU cell whose input and recurrent linear maps are graph networks."""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers,
        layer_type,
        num_heads,
        use_edge_features,
        negative_slope,
    ):
        """Initialize graph-valued GRU gates.

        Args:
            input_dim: Input node dimension.
            hidden_dim: Hidden-state dimension.
            num_layers: Graph layers per gate mapping.
            layer_type: Graph layer family.
            num_heads: Attention heads.
            use_edge_features: Whether distance features are enabled.
            negative_slope: Attention leaky-ReLU slope.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        gate_dim = 3 * self.hidden_dim
        common = {
            "output_dim": gate_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": int(num_layers),
            "layer_type": layer_type,
            "num_heads": int(num_heads),
            "use_edge_features": bool(use_edge_features),
            "negative_slope": float(negative_slope),
        }
        self.input_graph = GraphNetwork(input_dim=self.input_dim, **common)
        self.hidden_graph = GraphNetwork(input_dim=self.hidden_dim, **common)
        self.bias = nn.Parameter(torch.empty(gate_dim))
        self.reset_parameters()

    def reset_parameters(self):
        """Apply the official Graph-GRU initialization.

        Args:
            None.

        Returns:
            None.
        """
        bound = 1.0 / math.sqrt(self.hidden_dim)
        for name, parameter in self.named_parameters():
            if name.endswith("log_edge_bandwidth"):
                continue
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.uniform_(parameter, -bound, bound)

    def forward(self, inputs, hidden, adjacency, distances=None, node_mask=None):
        """Update all graph nodes once.

        Args:
            inputs: Input node features shaped ``[B,N,C]``.
            hidden: Previous hidden states shaped ``[B,N,H]``.
            adjacency: Receiver/source adjacency shaped ``[B,N,N]``.
            distances: Pairwise distances or ``None``.
            node_mask: Optional valid-node mask shaped ``[B,N]``.

        Returns:
            Updated hidden states shaped ``[B,N,H]``.
        """
        input_gates = self.input_graph(inputs, adjacency, distances)
        hidden_gates = self.hidden_graph(hidden, adjacency, distances)
        input_reset, input_update, input_candidate = input_gates.chunk(3, dim=-1)
        hidden_reset, hidden_update, hidden_candidate = hidden_gates.chunk(3, dim=-1)
        bias_reset, bias_update, bias_candidate = self.bias.chunk(3, dim=0)
        reset = torch.sigmoid(input_reset + hidden_reset + bias_reset)
        update = torch.sigmoid(input_update + hidden_update + bias_update)
        candidate = torch.tanh(
            input_candidate + reset * hidden_candidate + bias_candidate
        )
        result = (1.0 - update) * candidate + update * hidden
        if node_mask is not None:
            result = torch.where(node_mask.unsqueeze(-1), result, hidden)
        return result


class MTPGOGraphEncoder(nn.Module):
    """Encode temporal agent graphs with the official Graph-GRU recurrence."""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_mixtures,
        num_graph_layers,
        graph_layer,
        num_heads,
        dropout,
        use_edge_features,
        negative_slope,
    ):
        """Initialize the recurrent graph encoder.

        Args:
            input_dim: Dynamic node-feature dimension.
            hidden_dim: Graph-GRU hidden dimension.
            num_mixtures: Number of Gaussian mixture components.
            num_graph_layers: Graph layers per GRU mapping.
            graph_layer: Graph layer family.
            num_heads: Attention heads.
            dropout: Dropout before mixture logits.
            use_edge_features: Whether Gaussian distance features are used.
            negative_slope: Attention leaky-ReLU slope.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.embedding_dim = self.hidden_dim
        self.num_mixtures = int(num_mixtures)
        self.num_graph_layers = int(num_graph_layers)
        self.graph_layer = str(graph_layer)
        self.num_heads = int(num_heads)
        self.dropout_probability = float(dropout)
        self.use_edge_features = bool(use_edge_features)
        self.negative_slope = float(negative_slope)
        self._validate_parameters()
        self.initial_hidden = nn.Parameter(
            torch.empty(self.hidden_dim).uniform_(-1e-2, 1e-2)
        )
        self.cell = GraphGRUCell(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_graph_layers,
            layer_type=self.graph_layer,
            num_heads=self.num_heads,
            use_edge_features=self.use_edge_features,
            negative_slope=self.negative_slope,
        )
        self.dropout = nn.Dropout(self.dropout_probability)
        self.mixture_projection = nn.Linear(
            self.hidden_dim, self.num_mixtures
        )

    def _validate_parameters(self):
        """Validate encoder dimensions and dropout.

        Args:
            None.

        Returns:
            None.
        """
        if min(
            self.input_dim,
            self.hidden_dim,
            self.num_mixtures,
            self.num_graph_layers,
            self.num_heads,
        ) <= 0:
            raise ValueError("MTP-GO encoder dimensions must be positive.")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def forward(self, features, graph):
        """Encode all observed temporal graphs.

        Args:
            features: Node histories shaped ``[B,N,T,input_dim]``.
            graph: Temporal graph dictionary from ``MTPGOGraphPreprocessor``.

        Returns:
            Tuple of hidden history ``[B,N,T+1,H]`` and mixture logits
            ``[B,N,K]``.
        """
        batch_size, num_nodes, time_steps, _ = features.shape
        hidden = self.initial_hidden.view(1, 1, -1).expand(
            batch_size, num_nodes, -1
        )
        history = [hidden]
        for step in range(time_steps):
            hidden = self.cell(
                features[:, :, step],
                hidden,
                graph["observation_adjacency"][:, step],
                graph["observation_distances"][:, step],
                graph["observation_node_mask"][:, step],
            )
            history.append(hidden)
        encoded = torch.stack(history, dim=2)
        logits = self.mixture_projection(self.dropout(F.elu(hidden)))
        return encoded, logits
