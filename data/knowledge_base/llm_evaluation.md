# LLM Evaluation Concepts

## Purpose of an Evaluation Dataset

An LLM evaluation dataset provides a curated, versioned set of representative inputs, expected behaviors, and optional ground-truth labels used to measure system quality consistently across prompt, retrieval, and model changes. Versioning datasets prevents silent metric drift and makes regression testing repeatable.

## Deterministic Checks vs. LLM-as-a-Judge

Deterministic evaluators verify objective requirements such as JSON schema validity, required fact inclusion, citation presence, and policy compliance. Rubric-based LLM-as-a-Judge scoring complements deterministic checks for open-ended dimensions like relevance, groundedness, and completeness, and should be calibrated against human-labelled examples.

In Retrieval-Augmented Generation (RAG) systems, retrieval quality (whether relevant chunks were found) should be measured separately from answer generation quality so failures can be diagnosed accurately.
