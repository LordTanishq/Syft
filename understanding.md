
# Project Understanding

This project is a knowledge graph-based linter for stories written in text files. It aims to detect continuity errors in the narrative.

## Core Components

- **`kg_linter_poc.py`**: The main script that drives the knowledge graph creation and linting process.
  - It uses `spacy` for Natural Language Processing (NLP) to extract entities (characters, locations, etc.) and noun chunks from the text.
  - It uses `networkx` to build and manage the knowledge graph. Nodes in the graph represent characters and key facts, and edges represent a character knowing a fact.
  - It processes scenes in a sequential order, and for each scene, it checks if a character present in the scene has prior knowledge of the facts mentioned in the scene. If not, it flags a "plot hole".
  - It can automatically extract key facts from the scenes using either `spacy` or a local Large Language Model (LLM) via `llm_facts.py`.

- **`llm_facts.py`**: This module is responsible for interacting with a local LLM (e.g., Ollama) to extract key facts and characters from the story.
  - It sends the scene text to the LLM and parses the JSON response.
  - It has fallback mechanisms to handle different Ollama API endpoints (`/api/chat` and `/api/generate`).

- **`visualize_kg.py`**: A utility script to visualize the knowledge graph.
  - It uses `matplotlib` and `networkx` to generate a diagram of the graph, showing characters and facts as nodes, and their relationships as edges.

- **`scenes/`**: This directory contains the story, with each scene in a separate `.txt` file.

- **`requirements.txt`**: Specifies the Python dependencies: `spacy`, `networkx`, `matplotlib`, and `requests`.

## Workflow

1.  The user provides a set of scene files (e.g., `scenes/*.txt`).
2.  The `kg_linter_poc.py` script reads these files.
3.  Key facts are extracted from the scenes, either using `spacy` or an LLM.
4.  The script iterates through the scenes, building a knowledge graph.
5.  For each scene, it checks for continuity errors by seeing if a character is present with a fact they haven't "learned" yet.
6.  The `visualize_kg.py` script can be used to generate a visual representation of the final knowledge graph.

## Potential Issues

- The quality of the "plot hole" detection depends heavily on the accuracy of the fact and character extraction.
- The LLM-based fact extraction requires a running local LLM, which might be a setup hurdle for some users.
- The spaCy model needs to be downloaded separately.
