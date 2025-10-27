
# --- Imports ---
import spacy
import networkx as nx
import os
import glob
import argparse

import re
from collections import Counter

# --- Configuration ---
# KEY_FACTS will be auto-generated from scenes

def extract_key_facts(scenes, nlp, top_n=10):
    """
    Extract candidate facts from scenes using spaCy:
    - Named entities (ORG, LOC, FAC, EVENT, WORK_OF_ART, PRODUCT, etc.)
    - Noun chunks (filtered for length and capitalization)
    - Frequent capitalized phrases
    Returns a list of key facts.
    """
    from spacy.lang.en.stop_words import STOP_WORDS
    STOP_TOKENS = set([
        "the", "a", "an", "you", "she", "he", "they", "we", "i", "that", "title",
        "this", "it", "there", "here", "nobody", "someone", "something"
    ])

    def _clean_phrase(txt: str) -> str:
        # Collapse whitespace, strip quotes/newlines
        txt = re.sub(r"\s+", " ", txt.replace("\n", " ").replace("\r", " ")).strip()
        # Remove trailing punctuation-only
        txt = txt.strip('"\'`’“”.,:;!?()[]')
        return txt

    def _is_informative(txt: str) -> bool:
        if not txt or len(txt) < 3:
            return False
        lower = txt.lower()
        if lower in STOP_TOKENS or lower in STOP_WORDS:
            return False
        # Avoid phrases dominated by stopwords
        words = [w for w in re.findall(r"[A-Za-z0-9’'-]+", lower) if w]
        if not words:
            return False
        non_stop = [w for w in words if w not in STOP_WORDS and w not in STOP_TOKENS]
        if len(non_stop) == 0:
            return False
        # Avoid overly long phrases
        if len(words) > 8:
            return False
        return True

    candidates = []
    for scene in scenes:
        doc = nlp(scene["text"])
        # Named entities
        for ent in doc.ents:
            if ent.label_ in {"ORG", "LOC", "FAC", "EVENT", "WORK_OF_ART", "PRODUCT", "GPE", "NORP", "LAW"}:
                candidates.append(_clean_phrase(ent.text))
        # Noun chunks
        for chunk in doc.noun_chunks:
            txt = _clean_phrase(chunk.text)
            # Prefer capitalized or multi-word noun chunks
            if len(txt) > 2 and (txt[0].isupper() or " " in txt):
                candidates.append(txt)
        # Capitalized phrases (regex)
        for match in re.findall(r'([A-Z][a-zA-Z0-9\'’\-]+(?: [A-Z][a-zA-Z0-9\'’\-]+){0,4})', scene["text"]):
            match = _clean_phrase(match)
            if len(match) > 2:
                candidates.append(match)
    # Count and filter
    filtered = [c for c in (c.strip() for c in candidates) if _is_informative(c)]
    counter = Counter(filtered)
    # Remove common character names (PERSON entities)
    person_names = set()
    for scene in scenes:
        doc = nlp(scene["text"])
        person_names.update(ent.text for ent in doc.ents if ent.label_ == "PERSON")
    facts = [fact for fact, _ in counter.most_common(top_n*4) if fact not in person_names]
    # Deduplicate and keep top_n
    seen = set()
    key_facts = []
    for f in facts:
        if f not in seen:
            key_facts.append(f)
            seen.add(f)
        if len(key_facts) >= top_n:
            break
    return key_facts

def load_scenes_from_files(file_paths):
    """
    Given a list of .txt file paths, load each as a scene dict with id, title, text.
    Title is filename (without extension) or first line if present.
    """
    scenes = []
    for idx, fp in enumerate(sorted(file_paths), 1):
        try:
            with open(fp, encoding="utf-8") as f:
                lines = f.readlines()
                text = "".join(lines).strip()
                title = os.path.splitext(os.path.basename(fp))[0]
                if lines and lines[0].strip():
                    # Use first line as title if it's short
                    first_line = lines[0].strip()
                    if len(first_line) < 80:
                        title = first_line
                scenes.append({"id": idx, "title": title, "text": text})
        except Exception as e:
            print(f"Error reading {fp}: {e}")
    return scenes

def run_graph_linter_pipeline(scenes, key_facts=None):
    """
    Core mechanism: builds the graph and lints for errors while processing scenes in order.
    scenes: list of dicts with id, title, text
    key_facts: list of facts to track (auto-extracted if None)
    """
    G = nx.Graph()
    try:
        nlp = spacy.load("en_core_web_sm")
    except IOError:
        print("Error: spaCy model 'en_core_web_sm' not found.")
        print("Please run: python -m spacy download en_core_web_sm")
        return

    if key_facts is None:
        print("Auto-extracting key facts from scenes...")
        key_facts = extract_key_facts(scenes, nlp)
        print(f"  Key Facts: {key_facts}")

    print("--- [ Pensift Knowledge Graph Engine Running ] ---")
    lint_errors = []
    
    # Track which scene each fact is first introduced in
    fact_first_scene = {}

    for scene in scenes:
        scene_id = scene["id"]
        scene_text = scene["text"]
        print(f"\n--- Processing Scene {scene_id}: {scene['title']} ---")
        doc = nlp(scene_text)
        characters_present = {ent.text for ent in doc.ents if ent.label_ == "PERSON"}
        facts_mentioned = {fact for fact in key_facts if fact.lower() in scene_text.lower()}
        print(f"  Characters Present: {characters_present or 'None'}")
        print(f"  Facts Mentioned: {facts_mentioned or 'None'}")
        
        # Track first introduction of each fact
        for fact in facts_mentioned:
            if fact not in fact_first_scene:
                fact_first_scene[fact] = scene_id
        
        if facts_mentioned:
            for char in characters_present:
                for fact in facts_mentioned:
                    # Only flag as plot hole if:
                    # 1. Character doesn't know the fact yet (no edge in graph)
                    # 2. This is NOT the scene where the fact is first introduced
                    if not G.has_edge(char, fact) and fact_first_scene.get(fact) != scene_id:
                        error = (
                            f"⛔️ PLOT HOLE: Scene {scene_id}: Character '{char}' "
                            f"is present when '{fact}' is mentioned, "
                            f"but they have not learned this fact yet. "
                            f"(Fact first introduced in Scene {fact_first_scene[fact]})"
                        )
                        print(f"  {error}")
                        lint_errors.append(error)
        if characters_present and facts_mentioned:
            print(f"  Updating Knowledge...")
            for char in characters_present:
                for fact in facts_mentioned:
                    if not G.has_edge(char, fact):
                        G.add_edge(char, fact, scene_learned=scene_id)
                        print(f"    > '{char}' now KNOWS '{fact}' (from Scene {scene_id})")
    print("\n--- [ Linter Finished ] ---")
    if not lint_errors:
        print("✅ No character-based continuity errors found.")
    return lint_errors, G, key_facts

# --- Main Execution ---
def main():
    parser = argparse.ArgumentParser(description="Knowledge Graph Linter — process scenes from .txt files.")
    parser.add_argument("files", nargs="*", help="List of .txt files or glob patterns (e.g. scenes/*.txt)")
    parser.add_argument("--folder", type=str, help="Folder containing .txt files (all will be processed)")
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
        print("No .txt files provided. Usage: python kg_linter_poc.py --folder scenes/ OR python kg_linter_poc.py scene1.txt scene2.txt")
        return

    print(f"Processing {len(file_paths)} .txt files...")
    scenes = load_scenes_from_files(file_paths)
    # Auto-extract key facts
    key_facts = []
    if args.use_llm:
        try:
            from llm_facts import llm_extract_key_facts
            print("Extracting key facts via local LLM...")
            key_facts, _ = llm_extract_key_facts(
                scenes,
                top_n=args.top_n,
                model=args.llm_model,
                endpoint=args.ollama_url,
            )
            print(f"LLM Key Facts: {key_facts}")
        except Exception as e:
            print(f"Falling back to spaCy extraction (LLM failed): {e}")
    if not key_facts:
        try:
            nlp = spacy.load("en_core_web_sm")
        except IOError:
            print("Error: spaCy model 'en_core_web_sm' not found.")
            print("Please run: python -m spacy download en_core_web_sm")
            return
        key_facts = extract_key_facts(scenes, nlp, top_n=args.top_n)
        print(f"spaCy Key Facts: {key_facts}")
    lint_errors, final_graph, _ = run_graph_linter_pipeline(scenes, key_facts=key_facts)

    print("\n--- [ Final Knowledge Graph State ] ---")
    print("Nodes:", final_graph.nodes())
    print("Edges:")
    for edge in final_graph.edges(data=True):
        print(f"  ({edge[0]}) -[:KNOWS]-> ({edge[1]}) (Learned in: {edge[2]['scene_learned']})")

if __name__ == "__main__":
    main()
