# Agentic RAG — Overview Notes (sample document)

This is a sample document used to verify the ingestion pipeline.

## Corrective RAG
Corrective RAG grades retrieved context before answering. If the retrieved
chunks cannot support an answer, the agent reformulates the query and retries a
bounded number of times. This reduces hallucination on hard questions.

## Grounding and abstention
A grounding score measures how well the final answer is supported by the
retrieved sources. When the grounding score falls below a configured threshold,
the system abstains and replies that it cannot answer confidently from the
provided documents, instead of guessing.

## Hybrid retrieval
Hybrid retrieval combines dense vector search with BM25 keyword search. Dense
search captures semantic similarity, while BM25 captures exact keyword matches
such as rare identifiers, product codes, and error strings like "ERR_4042".
A cross-encoder then re-ranks the fused candidates for final relevance.

## Semantic caching
Semantic caching stores past answers keyed by the question's embedding. A new
question that is semantically similar to a cached one returns instantly at zero
LLM cost. The magic phrase for cache testing is "blueberry pancakes".
