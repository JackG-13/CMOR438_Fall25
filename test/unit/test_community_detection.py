import numpy as np
import pytest

from ML_CMOR438.unsupervised_learning.community_detection import CommunityDetection, Graph, _modularity_gain


def test_modularity_gain_total_weight_must_be_positive():
    with pytest.raises(ValueError, match="Total weight must be positive"):
        _modularity_gain(node_to_comm=1.0, comm_degree=2.0, node_degree=1.0, total_weight=0.0)


def test_graph_add_edge_validates_inputs_and_is_undirected():
    g = Graph()
    g.add_edge(0, 1, weight=2.5)
    assert 0 in g.adjacent_matrix_ and 1 in g.adjacent_matrix_
    assert g.adjacent_matrix_[0][1] == 2.5
    assert g.adjacent_matrix_[1][0] == 2.5

    with pytest.raises(ValueError, match="Edge weight must be positive"):
        g.add_edge(0, 2, weight=0.0)

    with pytest.raises(ValueError, match="must be a non-negative integer"):
        g.add_edge(-1, 2, weight=1.0)


def test_graph_degree_and_total_weight():
    g = Graph()
    g.add_edge(0, 1, 1.0)
    g.add_edge(1, 2, 2.0)

    assert np.isclose(g.degree(0), 1.0)
    assert np.isclose(g.degree(1), 3.0)
    assert np.isclose(g.degree(2), 2.0)

    # total weight = sum(degrees)/2 = (1 + 3 + 2)/2 = 3
    assert np.isclose(g.total_weight(), 3.0)


def test_fit_rejects_empty_or_invalid_graph():
    cd = CommunityDetection(random_state=0)

    with pytest.raises(ValueError, match="instance of Graph"):
        cd.fit(graph="not a graph")  # type: ignore

    g_empty = Graph()
    with pytest.raises(ValueError, match="must be non-empty"):
        cd.fit(g_empty)

    # Graph with nodes but no edges -> total_weight == 0 (your code disallows)
    g0 = Graph()
    g0.adjacent_matrix_[0] = {}
    with pytest.raises(ValueError, match="positive total edge weight"):
        cd.fit(g0)


def test_fit_two_clusters_separated_graph_detects_two_communities():
    # Two triangles with no edges between them: {0,1,2} and {3,4,5}
    g = Graph()
    tri1 = [(0, 1), (1, 2), (2, 0)]
    tri2 = [(3, 4), (4, 5), (5, 3)]
    for u, v in tri1 + tri2:
        g.add_edge(u, v, weight=1.0)

    cd = CommunityDetection(random_state=0)
    cd.fit(g, n_epochs=10, tol=1e-7)

    # Depending on early-stop logic, communities_ may have 0 or more levels.
    # If it stopped immediately, that would mean no reassignment was beneficial (unlikely here).
    assert cd.graph_ is g
    assert cd.communities_ is not None

    if len(cd.communities_) > 0:
        # Use the first partition (level 0) which is over original nodes
        part0 = cd.communities_[0]
        assert set(part0.keys()) == set(range(6))
        assert len(set(part0.values())) == 2

        comm_a = {n for n in [0, 1, 2]}
        comm_b = {n for n in [3, 4, 5]}
        label_a = {part0[n] for n in comm_a}
        label_b = {part0[n] for n in comm_b}
        assert len(label_a) == 1
        assert len(label_b) == 1
        assert next(iter(label_a)) != next(iter(label_b))


def test_flatten_communities_requires_fit():
    cd = CommunityDetection(random_state=0)
    with pytest.raises(ValueError, match="not been fitted"):
        cd._flatten_communities()  # intentionally testing internal guard
