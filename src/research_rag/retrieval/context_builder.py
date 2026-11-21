import tiktoken

from collections.abc import Callable

tokenizer = tiktoken.get_encoding("o200k_harmony")

def count_tokens(chunk: str) -> int:
    return len(tokenizer.encode(chunk))

def format_chunk(chunk: dict, source_id: str) -> str:
    document = chunk["document"]
    text = chunk["text"]

    return (
        f"[{source_id}]\n"
        f"Document: {document}\n"
        f"Text: {text}\n"
    )

def build_context(chunks: list[dict], token_budget: int, count_tokens: Callable[[str], int]) -> list[dict]:
    selected_chunks=[]
    formatted_chunks=[]
    
    for chunk in chunks:
        source_id = f"S{len(selected_chunks)+1}"
        formatted_chunk = format_chunk(chunk, source_id)
        candidate_context = "\n\n".join(
            [*formatted_chunks, formatted_chunk]
        )
        candidate_tokens = count_tokens(candidate_context)
        if candidate_tokens > token_budget:
            break
        selected_chunks.append(chunk)
        formatted_chunks.append(formatted_chunk)
    return selected_chunks


def assemble_context(
    selected_chunks: list[dict]
) -> tuple[str, dict[str, dict]]:

    formatted_chunks = []
    citations = {}

    for index, chunk in enumerate(selected_chunks, start=1):
        source_id = f"S{index}"

        formatted_chunks.append(
            format_chunk(chunk, source_id)
        )

        citations[source_id] = chunk

    context = "\n\n".join(formatted_chunks)

    return context, citations



    

        