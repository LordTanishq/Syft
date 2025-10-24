import sys
from kg_linter_poc import run_graph_linter_pipeline, KEY_FACTS
import networkx as nx
import matplotlib.pyplot as plt


def visualize_graph(save_path=None):
    """Run the existing pipeline and produce a visual graph.

    - Characters are blue circles
    - Facts (from KEY_FACTS) are orange squares
    - Edges are labeled with the scene id where the knowledge was learned (if available)
    """
    result = run_graph_linter_pipeline()
    if not result:
        print("Visualization aborted: pipeline did not return a graph. Make sure spaCy model 'en_core_web_sm' is installed.")
        return

    lint_errors, G = result

    if G.number_of_nodes() == 0:
        print("Graph is empty — nothing to visualize.")
        return

    # Determine fact vs character nodes
    facts = {f for f in KEY_FACTS if f in G.nodes()}
    characters = [n for n in G.nodes() if n not in facts]

    # Layout
    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(10, 7))
    # Draw characters
    if characters:
        nx.draw_networkx_nodes(G, pos, nodelist=characters, node_color="#87CEEB", node_shape="o", node_size=1200, edgecolors="k")
    # Draw facts
    if facts:
        nx.draw_networkx_nodes(G, pos, nodelist=list(facts), node_color="#FFA500", node_shape="s", node_size=1400, edgecolors="k")

    # Draw edges and labels
    nx.draw_networkx_edges(G, pos)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")

    # Edge labels show the scene where the knowledge was learned (if available)
    edge_labels = {}
    for u, v, data in G.edges(data=True):
        if isinstance(data, dict) and "scene_learned" in data:
            edge_labels[(u, v)] = data["scene_learned"]
    if edge_labels:
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color="gray")

    plt.title("Knowledge Graph — Characters (blue) and Facts (orange)")
    plt.axis("off")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved graph image to: {save_path}")

    plt.show()


if __name__ == "__main__":
    # Allow optional save path via CLI
    save_to = None
    if len(sys.argv) > 1:
        save_to = sys.argv[1]

    visualize_graph(save_to)
