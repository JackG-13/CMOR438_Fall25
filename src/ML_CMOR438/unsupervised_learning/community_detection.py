"""
Implementation of the Community Detection algorithm using the Louvain method.
"""

from __future__ import annotations
from typing import Tuple, Optional, Sequence, List, Callable, Union, Dict
import numpy as np

__all__ = ["CommunityDetection"]

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]

# Helper functions

def _modularity_gain(node_to_comm: float, comm_degree: float, node_degree: float, total_weight: float) -> float:
    """
    Calculate the modularity gain of moving a node to a different community.

    Parameters
    ----------
    node_to_comm: float
        The sum of weights of edges from the node to the target community.
    comm_degree: float
        The total degree of the target community.
    node_degree: float
        The degree of the node.
    total_weight: float
        The total weight of all edges in the graph.

    Returns
    -------
    gain: float
        The modularity gain from moving the node to the target community.
    """
    if total_weight <= 0:
        raise ValueError(f"Total weight must be positive; got {total_weight}.")
    gain = (node_to_comm / (2*total_weight)) - (comm_degree * node_degree) / (4 * total_weight ** 2)
    return gain

# Base Class

class Graph:
    """
    A graph representation for community detection.

    Attributes
    ----------
    adjacent_matrix_: Dict[int, Dict[int, float]]
        Adjacency matrix representing the graph.
    """
    def __init__(self):
        self.adjacent_matrix_: Dict[int, Dict[int, float]] = {}
    
    def add_edge(self, u: int, v: int, weight: float = 1.0):
        """
        Add an edge to the graph.

        Parameters
        ----------
        u: int
            The starting node of the edge.
        v: int
            The ending node of the edge.
        weight: float
            The weight of the edge.
        """
        if weight <= 0:
            raise ValueError(f"Edge weight must be positive; got {weight}.")
        if (u < 0) or (not isinstance(u, (int, np.integer))):
            raise ValueError(f"Node u must be a non-negative integer; got {u}.")
        if (v < 0) or (not isinstance(v, (int, np.integer))):
            raise ValueError(f"Node v must be a non-negative integer; got {v}.")
        
        if u not in self.adjacent_matrix_:
            self.adjacent_matrix_[u] = {}
        if v not in self.adjacent_matrix_:
            self.adjacent_matrix_[v] = {}
        self.adjacent_matrix_[u][v] = weight
        self.adjacent_matrix_[v][u] = weight  # Undirected graph
    
    def nodes(self) -> List[int]:
        """
        Returns the list of nodes in the graph.
        """
        return list(self.adjacent_matrix_.keys())

    def degree(self, node: int) -> float:
        """
        Returns the degree of a given node.
        """
        if node not in self.adjacent_matrix_:
            return 0.0
        return sum(self.adjacent_matrix_[node].values())
    
    def total_weight(self) -> float:
        """
        Returns the total weight of all edges in the graph.
        """
        return sum(self.degree(node) for node in self.nodes()) / 2.0
    
    def neighbors(self, node: int) -> Dict[int, float]:
        """
        Returns the neighbors of a given node and the weights of the connecting edges.
        """
        if node not in self.adjacent_matrix_:
            return {}
        return self.adjacent_matrix_[node]


class CommunityDetection:
    """
    Community Detection using the Louvain method.
    
    Attributes
    ----------
    graph_: Graph
        The graph on which community detection is performed.
    communities_: List[Dict[int, int]]
        Classification of each node into communities for each level.
    rng: np.random.Generator, default seed = 1.
        Random number generator for node shuffling during local reassignment.
    """
    def __init__(self, random_state: int = 1):
        if (not isinstance(random_state, int)):
            raise ValueError(f"random_state must be an integer; got {random_state}.")
        self.rng = np.random.default_rng(random_state)

        self.graph_: Optional[Graph] = None
        self.communities_: Optional[List[Dict[int, int]]] = None
    

    def _local_reassignment(self, graph: Graph, tol: float) -> Tuple[Dict[int, int], bool]:
        """
        Reassign nodes to communities until no modularity gain is possible.
        This is the first step in each iteration of the Louvain method.

        Parameters
        ----------
        graph: Graph
            The input graph.
        tol: float
            The tolerance for modularity gain to continue reassignment.
        
        Returns
        -------
        Dict[int, int]
            Reassigned nodes.
        changed: bool
            If False, no assignment were changed in this iteration, and the process terminates.
        """
        if (not isinstance(graph, Graph)):
            raise ValueError("Input must be an instance of Graph.")
        if len(graph.nodes()) == 0:
            raise ValueError("Input graph must be non-empty.")
        if graph.total_weight() == 0:
            raise ValueError("Input graph must have positive total edge weight.")

        nodes = graph.nodes()
        total_weights = graph.total_weight()
        changed = False

        # Initialize community assignment: Every node is its own community
        comms = {node: node for node in nodes}
        comm_degrees = {node: graph.degree(node) for node in nodes}
        
        # Iterate through the nodes for reassignment until modularity gain is within the tolerance.
        improved = True
        while improved:
            improved = False
            self.rng.shuffle(nodes) # Shuffle to avoid order bias or local optima.
            for node in nodes:
                node_comm = comms[node]
                node_degree = graph.degree(node)
                comm_degrees[node_comm] -= node_degree # Temporarily remove node from its community.                 

                # Iterate through neighbor nodes' communities for potential reassignment.
                node_to_comm_dict = {} # Total weights of node to each community.
                for neighbor, weight in graph.neighbors(node).items():
                    neighbor_comm = comms[neighbor]
                    if neighbor_comm not in node_to_comm_dict:
                        node_to_comm_dict[neighbor_comm] = 0.0
                    node_to_comm_dict[neighbor_comm] += weight
                
                max_gain = 0.0
                best_comm = node_comm
                for target_comm, node_to_comm in node_to_comm_dict.items():
                    gain = _modularity_gain(node_to_comm, comm_degrees[target_comm], node_degree, total_weights)
                    if gain > max_gain:
                        max_gain = gain
                        best_comm = target_comm
                
                # Reassign node to the best community if modularity gain exceeds tolerance.
                if (best_comm != node_comm) and (max_gain > tol):
                    comms[node] = best_comm
                    improved = True
                    changed = True
                
                # Add node degree to the best (possibly new) community
                comm_degrees[best_comm] = comm_degrees.get(best_comm, 0.0) + node_degree 
        
        return self._relabel_communities(comms), changed


    def _aggregate_graph(self, graph: Graph, comms: Dict[int, int]) -> Graph:
        """
        Combine established communities into single nodes to form a new coarse graph.

        Parameters
        ----------
        graph: Graph
            The input graph.
        comms: Dict[int, int]
            Current community assignments of nodes.

        Returns
        -------
        new_graph: Graph
            The aggregated coarse graph.
        """
        from collections import defaultdict
        edge_weights = defaultdict(lambda: defaultdict(float))

        for u in graph.nodes():
            for v, weight in graph.neighbors(u).items():
                if u <= v: # Avoid double counting loops when nodes u, v belong to same community.
                    comms_u = comms[u]
                    comms_v = comms[v]
                    edge_weights[comms_u][comms_v] += weight
                    if comms_u != comms_v:
                        edge_weights[comms_v][comms_u] += weight    
        
        new_graph = Graph()
        new_graph.adjacent_matrix_ = {comm: dict(neighs) for comm, neighs in edge_weights.items()}
        return new_graph

    
    def _relabel_communities(self, comms: Dict[int, int]) -> Dict[int, int]:
        """
        Relabel communities to have consecutive integer labels starting from 0.

        Parameters
        ----------
        comms: Dict[int, int]
            Current community assignments of nodes.
        
        Returns
        -------
        new_comms: Dict[int, int]
            Relabeled community assignments of nodes.
        """
        unique_comms = sorted(set(comms.values()))
        comm_mapping = {old_comm: new_comm for new_comm, old_comm in enumerate(unique_comms)}
        new_comms = {node: comm_mapping[comm] for node, comm in comms.items()}
        return new_comms


    def _flatten_communities(self) -> List[Dict[int, int]]:
        """
        Denote the communities at each level in terms of the original nodes.
        """
        if self.communities_ is None:
            raise ValueError("Model has not been fitted yet; communities_ is None.")
        
        mapping = self.communities_[0].copy()
        flat_communities = [mapping]
        for level in range (1, len(self.communities_)):
            higher_level = self.communities_[level]
            mapping = {node: higher_level[comm] for node, comm in mapping.items()}
            flat_communities.append(mapping)
        return flat_communities


    def fit(self, graph: Graph, n_epochs: int = 50, tol: float = 1e-7) -> CommunityDetection:
        """
        Fit the Community Detection model to the graph using the Louvain method.

        Parameters
        ----------
        graph: Graph
            The input graph.
        n_epochs: int
            The number of iterations for the Louvain method.
        tol: float
            The tolerance for modularity gain to continue local reassignment.
        
        Returns
        -------
        self: CommunityDetection
            Fitted CommunityDetection instance.
        """
        if (not isinstance(graph, Graph)):
            raise ValueError("Input must be an instance of Graph.")
        if len(graph.nodes()) == 0:
            raise ValueError("Input graph must be non-empty.")
        if graph.total_weight() == 0:
            raise ValueError("Input graph must have positive total edge weight.")
        if (n_epochs <= 0) or (not isinstance(n_epochs, int)):
            raise ValueError(f"n_epochs must be a positive integer; got {n_epochs}.")

        self.graph_ = graph
        self.communities_ = []
        current_graph = graph
        for level in range(n_epochs):
            partition, changed = self._local_reassignment(current_graph, tol)

            if (len(set(partition.values())) == len(current_graph.nodes())) or (not changed):
                # No change in community assignments; stop early.
                break

            self.communities_.append(partition) # Append community assignment on each level if changes were made.


            current_graph = self._aggregate_graph(current_graph, partition) # Form new coarse graph.
        
        return self



            

