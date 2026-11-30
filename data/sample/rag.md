# Retrieval-augmented generation

Retrieval-augmented generation (RAG) answers a question in two steps. First, a retriever finds the passages most relevant to the question in a document collection. Then a language model writes an answer grounded in those passages.

Documents are split into chunks before indexing. Overlapping chunks keep context that would otherwise be cut at a boundary. BM25 is a classic lexical ranking function that scores a chunk using term frequency, inverse document frequency and chunk length normalisation.

Citations make answers verifiable: each claim points to the passage it comes from. When the documents do not contain the answer, a good RAG system says so instead of inventing one.
