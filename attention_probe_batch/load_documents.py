"""Reconstruct retrieved *documents* from LightRAG file_path IDs.

This is NOT an exact replay of LightRAG chunks. File IDs follow the indexing
order defined by confrag_eval/common.py's source_map().
"""
import re
from pathlib import Path


def clean_excerpt(text, limit):
    """Remove obvious Markdown clutter, then retain a reproducible short excerpt."""
    text = re.sub(r'!\[[^\]]*\]\([^)]*\)', ' ', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'(?im)^\s*(?:URL Source|Published Time|Markdown Content)\s*:.*$', ' ', text)
    text = re.sub(r'(?m)^\s*[#=*\-]{3,}\s*$', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:limit]


def build_source_lookup(gold_rows):
    """Match the global nonempty-document counter from the LightRAG loader."""
    lookup = {}
    for row in gold_rows:
        for web in row.get('websites', []):
            if web.get('content'):
                lookup[str(len(lookup))] = {
                    'question_id': str(row['id']),
                    'index': web.get('index'),
                    'content': web['content'],
                }
    return lookup


def reconstructed_chunks(record, lookup, char_limit=350, max_chunks=5):
    """Keep exact reference order; retrieve *source-document* text by file_path."""
    response = record.get('response') or {}
    if not isinstance(response, dict):
        return []
    chunks = []
    for rank, ref in enumerate(response.get('references') or [], 1):
        if len(chunks) >= max_chunks:
            break
        if not isinstance(ref, dict):
            continue
        path = str(ref.get('file_path', ''))
        source = lookup.get(path) or lookup.get(Path(path).name)
        if not source:
            continue
        excerpt = clean_excerpt(source['content'], char_limit)
        if not excerpt:
            continue
        chunks.append({
            'rank': rank, 'file_path': path,
            'text': excerpt, 'source_question_id': source['question_id'],
            'source_index': source['index'], 'evidence_type': 'reconstructed_document_excerpt',
        })
    return chunks
