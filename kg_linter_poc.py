import spacy
import networkx as nx

# --- Configuration ---

KEY_FACTS = [
    "Hidden Cave",
    "Shadow Amulet"
]

# This story has a more complex plot hole.
# Charlie shouldn't know about the "Hidden Cave" in Scene 2.
STORY_DATA = [
    {
        "id": 1,
        "title": "The Journal",
        "text": "Alice and Bob entered the library. Alice found an old journal. 'Look!' she said, 'It describes a Hidden Cave!' Bob nodded."
    },
    {
        "id": 2,
        "title": "Charlie's Plan",
        "text": "Meanwhile, Charlie met with his contact, Eve. 'I've heard rumors,' Charlie said, 'I need to find that Hidden Cave before Alice does.'"
    },
    {
        "id": 3,
        "title": "The Amulet",
        "text": "Alice and Bob found the Hidden Cave. Inside, they discovered the Shadow Amulet. 'This is it!' Bob exclaimed."
    },
    {
        "id": 4,
        "title": "The Meeting",
        "text": "Alice and Bob finally met up with Charlie. 'You'll never guess what we found,' Alice said. 'It's a place called the Hidden Cave, and we found the Shadow Amulet there.'"
    }
]

# --- NLP & Knowledge Graph Engine ---

def run_graph_linter_pipeline():
    """
    This is the core "working mechanism."
    It builds the graph and lints for errors *at the same time*.
    """
    
    # 1. Initialize the Knowledge Graph
    # This graph will store nodes (Characters, Facts)
    # and edges (e.g., "KNOWS")
    G = nx.Graph() 
    
    # 2. Load NLP Model
    try:
        nlp = spacy.load("en_core_web_sm")
    except IOError:
        print("Error: spaCy model 'en_core_web_sm' not found.")
        print("Please run: python -m spacy download en_core_web_sm")
        return

    print("--- [ Pensift Knowledge Graph Engine Running ] ---")
    lint_errors = []

    # 3. Process scenes IN ORDER (this is crucial)
    for scene in STORY_DATA:
        scene_id = scene["id"]
        scene_text = scene["text"]
        
        print(f"\n--- Processing Scene {scene_id}: {scene['title']} ---")
        
        # Analyze the scene
        doc = nlp(scene_text)
        
        # Find all characters and facts in this scene
        characters_present = {ent.text for ent in doc.ents if ent.label_ == "PERSON"}
        facts_mentioned = {fact for fact in KEY_FACTS if fact.lower() in scene_text.lower()}
        
        print(f"  Characters Present: {characters_present or 'None'}")
        print(f"  Facts Mentioned: {facts_mentioned or 'None'}")

        # --- 4. LINTING PHASE (Run *before* updating knowledge) ---
        # "Does anyone here mention a fact they shouldn't know yet?"
        if facts_mentioned:
            for char in characters_present:
                for fact in facts_mentioned:
                    # Check if an edge exists between the character and the fact
                    if not G.has_edge(char, fact):
                        # This character is in a scene with a fact they don't "KNOW"
                        error = (
                            f"⛔️ PLOT HOLE: Scene {scene_id}: Character '{char}' "
                            f"is present when '{fact}' is mentioned, "
                            f"but they have not learned this fact yet."
                        )
                        print(f"  {error}")
                        lint_errors.append(error)

        # --- 5. KNOWLEDGE UPDATE PHASE (Run *after* linting) ---
        # "Now that the scene is over, update what everyone knows."
        # This is the "Knowledge Spread" logic.
        if characters_present and facts_mentioned:
            print(f"  Updating Knowledge...")
            for char in characters_present:
                for fact in facts_mentioned:
                    if not G.has_edge(char, fact):
                        # Create a new "KNOWS" edge in the graph
                        G.add_edge(char, fact, scene_learned=scene_id)
                        print(f"    > '{char}' now KNOWS '{fact}' (from Scene {scene_id})")

    print("\n--- [ Linter Finished ] ---")
    if not lint_errors:
        print("✅ No character-based continuity errors found.")
    
    return lint_errors, G

# --- Main Execution ---

if __name__ == "__main__":
    lint_errors, final_graph = run_graph_linter_pipeline()
    
    print("\n--- [ Final Knowledge Graph State ] ---")
    print("Nodes:", final_graph.nodes())
    print("Edges:")
    for edge in final_graph.edges(data=True):
        print(f"  ({edge[0]}) -[:KNOWS]-> ({edge[1]}) (Learned in: {edge[2]['scene_learned']})")
