
import sys
import os
import glob
import argparse
from kg_linter_poc import run_graph_linter_pipeline, extract_key_facts, load_scenes_from_files
import networkx as nx
import matplotlib.pyplot as plt

def visualize_graph(scenes, save_path=None, top_n=10, use_llm=False, llm_model="mistral", ollama_url="http://localhost:11434/api/chat"):
    """Run the pipeline on scenes and produce a visual graph with auto-extracted key facts."""
    key_facts = []
    if use_llm:
        try:
            from llm_facts import llm_extract_key_facts
            print("Extracting key facts via local LLM...")
            key_facts, _ = llm_extract_key_facts(
                scenes,
                top_n=top_n,
                model=llm_model,
                endpoint=ollama_url,
            )
            print(f"LLM Key Facts: {key_facts}")
        except Exception as e:
            print(f"LLM extraction failed: {e}")
    if not key_facts:
        try:
            import spacy
            nlp = spacy.load("en_core_web_sm")
        except Exception:
            print("Visualization aborted: spaCy model 'en_core_web_sm' not found. Please run: python -m spacy download en_core_web_sm")
            return
        key_facts = extract_key_facts(scenes, nlp, top_n=top_n)
        print(f"spaCy Key Facts: {key_facts}")
    result = run_graph_linter_pipeline(scenes, key_facts=key_facts)
    if not result:
        print("Visualization aborted: pipeline did not return a graph.")
        return
    lint_errors, G, _ = result
    if G.number_of_nodes() == 0:
        print("Graph is empty — nothing to visualize.")
        return
    facts = {f for f in key_facts if f in G.nodes()}
    characters = [n for n in G.nodes() if n not in facts]
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(10, 7))
    if characters:
        nx.draw_networkx_nodes(G, pos, nodelist=characters, node_color="#87CEEB", node_shape="o", node_size=1200, edgecolors="k")
    if facts:
        nx.draw_networkx_nodes(G, pos, nodelist=list(facts), node_color="#FFA500", node_shape="s", node_size=1400, edgecolors="k")
    nx.draw_networkx_edges(G, pos)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")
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

def main():
    parser = argparse.ArgumentParser(description="Visualize Knowledge Graph from .txt scenes.")
    parser.add_argument("files", nargs="*", help="List of .txt files or glob patterns (e.g. scenes/*.txt)")
    parser.add_argument("--folder", type=str, help="Folder containing .txt files (all will be processed)")
    parser.add_argument("--save", type=str, help="Path to save PNG image of graph")
    parser.add_argument("--top_n", type=int, default=10, help="Number of key facts to auto-extract")
    parser.add_argument("--use_llm", action="store_true", help="Use local LLM (Ollama) to extract key facts")
    parser.add_argument("--llm_model", type=str, default="mistral", help="LLM model name (e.g., 'mistral')")
    parser.add_argument("--ollama_url", type=str, default="http://localhost:11434/api/chat", help="Ollama chat endpoint URL")
    args = parser.parse_args()
    file_paths = []
    if args.folder:
        file_paths = glob.glob(os.path.join(args.folder, "*.txt"))
    if args.files:
        for f in args.files:
            if "*" in f or "?" in f:
                file_paths.extend(glob.glob(f))
            else:
                file_paths.append(f)
    file_paths = list(set(file_paths))
    if not file_paths:
        print("No .txt files provided. Usage: python visualize_kg.py --folder scenes/ OR python visualize_kg.py scene1.txt scene2.txt")
        return
    print(f"Processing {len(file_paths)} .txt files...")
    scenes = load_scenes_from_files(file_paths)
    visualize_graph(
        scenes,
        save_path=args.save,
        top_n=args.top_n,
        use_llm=args.use_llm,
        llm_model=args.llm_model,
        ollama_url=args.ollama_url,
    )

if __name__ == "__main__":
    main()
