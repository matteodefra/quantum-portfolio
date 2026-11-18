"""Open graphs: a graph with a set of input vertices and a set of output vertices.

In MBQC an open graph (G, I, O) defines the resource state:
  - input vertices hold an arbitrary input state,
  - all other vertices start in |+>,
  - a CZ gate is applied on every edge.
Non-output vertices are measured. Output vertices hold the result.
"""
from dataclasses import dataclass, field

import networkx as nx


@dataclass
class OpenGraph:
    """An open graph (G, I, O).

    Vertices must be the integers 0..n-1. We use the vertex label as the
    qubit index in Qiskit circuits.
    """
    graph: nx.Graph
    inputs: list
    outputs: list
    # Vertices that are measured = all vertices that are not outputs.
    measured: list = field(init=False)

    def __post_init__(self):
        n = self.graph.number_of_nodes()
        if sorted(self.graph.nodes) != list(range(n)):
            raise ValueError("Vertices must be labelled 0..n-1.")
        self.inputs = sorted(self.inputs)
        self.outputs = sorted(self.outputs)
        self.measured = [v for v in range(n) if v not in self.outputs]

    @property
    def n(self):
        return self.graph.number_of_nodes()


def odd_neighbourhood(graph, K):
    """Return Odd(K): the vertices that have an odd number of neighbours in K."""
    count = {}
    for k in K:
        for w in graph.neighbors(k):
            count[w] = count.get(w, 0) + 1
    return {w for w, c in count.items() if c % 2 == 1}


def chain(length):
    """Linear open graph 0-1-...-(length-1). Input = {0}, output = {length-1}.

    With angles a_0..a_{length-2} this pattern applies J(a_{k})...J(a_0)
    to the input qubit (see pattern.j_gate for the convention).
    """
    return OpenGraph(nx.path_graph(length), inputs=[0], outputs=[length - 1])


def brickwork_like(width, depth):
    """A small 'brickwork-like' open graph: 'width' wires of length 'depth',
    with vertical links between neighbouring wires at alternating columns.

    Inputs are the first column, outputs are the last column. This graph is a
    useful test case because it has a gflow but no simple 'one wire' structure.
    """
    G = nx.Graph()
    idx = lambda w, d: w * depth + d   # vertex label for wire w, column d
    for w in range(width):
        for d in range(depth):
            G.add_node(idx(w, d))
            if d > 0:
                G.add_edge(idx(w, d - 1), idx(w, d))
    for d in range(1, depth - 1):
        for w in range(width - 1):
            # Vertical links at alternating columns, like the brickwork state.
            if (d + w) % 2 == 1:
                G.add_edge(idx(w, d), idx(w + 1, d))
    inputs = [idx(w, 0) for w in range(width)]
    outputs = [idx(w, depth - 1) for w in range(width)]
    return OpenGraph(G, inputs, outputs)
