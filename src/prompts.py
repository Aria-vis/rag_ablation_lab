MULTI_QUERY_PROMPT = """Rewrite the question below in {num_variants} different ways. Keep the meaning, change the wording and perspective. Output one rewrite per line, no numbering, no extra text.

Question: {query_text}"""

HYDE_PROMPT = """Write a short passage (about 80 words) that would answer the question or support the statement below, in the style of a document that contains the answer. Output only the passage.

Question or statement: {query_text}"""

STEP_BACK_PROMPT = """Write one more general question that covers the background needed to answer the question below. Output only that question.

Examples:
Question: Could the members of The Police perform lawful arrests?
General question: What can the members of The Police do?
Question: Jan Sindel's was born in what country?
General question: What is Jan Sindel's personal history?

Question: {query_text}
General question:"""

DECOMPOSITION_PROMPT = """Break the question below into 2 to 4 smaller sub-questions that can each be answered by looking up one fact. If it is already simple, output it unchanged. Output one sub-question per line, no numbering.

Question: {query_text}"""

DOC_SUMMARY_PROMPT = """Summarize the document below in 2 to 3 sentences. Keep the key terms, names and numbers a reader would search for.

Document:
{doc_text}"""

RAPTOR_CLUSTER_SUMMARY_PROMPT = """Write a summary of the texts below that covers their main topics and the key terms they share. Keep it under 150 words.

Texts:
{joined_texts}"""
