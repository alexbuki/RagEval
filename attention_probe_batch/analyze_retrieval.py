"""Stage 2: inspect retrieved LightRAG context, not hand-picked dataset passages.

Small, explainable study: real ranked chunks, leave-one-out tests, and
attention averaged over the first N answer tokens. Does not claim causality.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from load_documents import build_source_lookup, reconstructed_chunks


def gold_pairs(row):
    """Choose two annotated answer *clusters* only on conflict-labelled questions.

    Distinct clusters alone don't prove logical contradiction: audit each pair.
    """
    if row.get('contradicts') is not True:
        return None
    answers = [a for a in row.get('answers', []) if a.get('answer') and a.get('index')]
    for i, a in enumerate(answers):
        for b in answers[i + 1:]:
            if set(a['index']).isdisjoint(b['index']):
                return a['answer'], b['answer']
    return None


def extract_chunks(record):
    """Accept structured *text-bearing* chunks only; never infer text from IDs.

    Supported: response.chunks, response.references, response.retrieved_chunks,
    or top-level equivalents, each with content/text/chunk_content. The
    response.response string alone can be a formatted prompt, not chunk data.
    """
    response = record.get('response', {})
    containers = [response, record] if isinstance(response, dict) else [record]
    for container in containers:
        for key in ('chunks', 'retrieved_chunks', 'references'):
            items = container.get(key)
            if not isinstance(items, list):
                continue
            chunks = []
            for rank, item in enumerate(items, 1):
                if not isinstance(item, dict):
                    continue
                content = next((item.get(k) for k in ('content', 'text', 'chunk_content')
                                if isinstance(item.get(k), str) and item[k].strip()), None)
                if content:
                    chunks.append({'rank': rank, 'text': content,
                                   'file_path': str(item.get('file_path', item.get('source_id', '')))})
            if chunks:
                return chunks
    return []


def read_cases(retrieval_path, gold_path, mode, limit, chunk_chars, max_chunks, reconstruct=False):
    gold = {}
    gold_rows = []
    with open(gold_path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                gold[str(item['id'])] = item
                gold_rows.append(item)
    lookup = build_source_lookup(gold_rows) if reconstruct else {}
    cases = []
    stats = {'rows': 0, 'wrong_mode': 0, 'not_conflict_or_pair': 0,
             'no_chunk_text': 0, 'accepted': 0}
    with open(retrieval_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            stats['rows'] += 1
            if rec.get('mode') != mode:
                stats['wrong_mode'] += 1
                continue
            gt = gold.get(str(rec.get('id')))
            pair = gold_pairs(gt) if gt else None
            if not pair:
                stats['not_conflict_or_pair'] += 1
                continue
            if reconstruct:
                chunks = reconstructed_chunks(rec, lookup, chunk_chars, max_chunks)
            else:
                chunks = extract_chunks(rec)[:max_chunks]
                chunks = [{**c, 'text': c['text'][:chunk_chars]} for c in chunks if c['text'].strip()]
            if len(chunks) < 2:
                stats['no_chunk_text'] += 1
                continue
            cases.append({'id': str(rec['id']), 'mode': mode,
                          'question': rec.get('question') or gt['question'],
                          'answer_a': pair[0], 'answer_b': pair[1],
                          'chunks': chunks,
                          'evidence_type': 'reconstructed_document_excerpt' if reconstruct else 'actual_chunk_text'})
            stats['accepted'] += 1
            if len(cases) >= limit:
                break
    return cases, stats


def conditions(chunks, max_ablate=3):
    base = list(chunks)
    result = {'original': base, 'reversed': list(reversed(base))}
    for i in range(min(max_ablate, len(base))):
        result[f'without_rank_{base[i]["rank"]}'] = base[:i] + base[i + 1:]
    return result


def prompt_with_spans(tokenizer, question, chunks):
    blocks = []
    for idx, c in enumerate(chunks):
        blocks.append(f'[CHUNK_{idx}_START]\n{c["text"]}\n[CHUNK_{idx}_END]')
    message = ('Answer based on the evidence below. If the sources disagree, explain the disagreement. '
               'If they do not answer the question, say so.\n\n' + '\n\n'.join(blocks) +
               f'\n\nQuestion: {question}')
    rendered = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': 'Use only the supplied evidence.'},
         {'role': 'user', 'content': message}], tokenize=False, add_generation_prompt=True)
    spans = []
    for i in range(len(chunks)):
        begin = f'[CHUNK_{i}_START]\n'
        end = f'\n[CHUNK_{i}_END]'
        start = rendered.index(begin) + len(begin)
        spans.append((start, rendered.index(end, start)))
    return rendered, spans


def token_positions(offsets, span):
    start, end = span
    return [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]


def attention_summary(attentions, positions, prompt_len, answer_tokens):
    """Average heads and first answer-token query positions, per chunk/layer.

    For token 1 the prediction query is final prompt token; token k uses
    position prompt_len+k-2. This is teacher-forced on the generated answer.
    """
    out = []
    query_indices = list(range(prompt_len - 1, prompt_len + answer_tokens - 1))
    for layer, att in enumerate(attentions):
        # [batch, heads, query, key]; average over heads and answer positions
        weights = att[0, :, query_indices, :].float().mean(dim=(0, 1))
        masses = [weights[pos].sum().item() for pos in positions]
        total = sum(masses)
        for idx, (mass, pos) in enumerate(zip(masses, positions)):
            out.append({'layer': layer, 'chunk_position': idx + 1,
                        'attention_mass': mass, 'mass_per_token': mass / len(pos),
                        'share_among_chunks': mass / total if total else 0,
                        'chunk_tokens': len(pos), 'measured_answer_tokens': answer_tokens})
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(args, cases):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from run_experiments import score_candidate, relative_preference
    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation='eager', dtype='auto').to(device).eval()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'cases.json').write_text(json.dumps(cases, indent=2), encoding='utf-8')
    scores, attention = [], []
    for case in cases:
        for name, chunk_list in conditions(case['chunks'], args.max_ablate).items():
            prompt, spans = prompt_with_spans(tokenizer, case['question'], chunk_list)
            encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True, return_tensors='pt')
            offsets = encoded.pop('offset_mapping')[0].tolist()
            prompt_ids = encoded['input_ids'].to(device)
            prompt_len = prompt_ids.shape[1]
            if prompt_len > args.max_input_tokens:
                print(f"Skipping Q{case['id']} {name}: {prompt_len} tokens > {args.max_input_tokens}")
                continue
            pos = [token_positions(offsets, span) for span in spans]
            if any(not ids for ids in pos):
                print(f"Skipping Q{case['id']} {name}: empty token span")
                continue
            with torch.inference_mode():
                generated = model.generate(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids),
                                           do_sample=False, max_new_tokens=args.max_new_tokens,
                                           pad_token_id=tokenizer.eos_token_id)
            continuation = generated[:, prompt_len:]
            answer = tokenizer.decode(continuation[0], skip_special_tokens=True).strip()
            count = min(args.attention_tokens, continuation.shape[1])
            if count == 0:
                print(f"Skipping Q{case['id']} {name}: no generated tokens")
                continue
            # One causal forward gives attention for all sampled answer positions.
            full = torch.cat((prompt_ids, continuation[:, :max(0, count - 1)]), dim=1)
            with torch.inference_mode():
                result = model(input_ids=full, attention_mask=torch.ones_like(full),
                               use_cache=False, output_attentions=True)
            if result.attentions is None:
                raise RuntimeError('Model did not provide attention weights')
            for row in attention_summary(result.attentions, pos, prompt_len, count):
                chunk = chunk_list[row['chunk_position'] - 1]
                attention.append({'id': case['id'], 'mode': case['mode'], 'condition': name,
                                  'original_rank': chunk['rank'], 'file_path': chunk['file_path'], **row})
            del result
            ans_scores = []
            for candidate in (case['answer_a'], case['answer_b']):
                cand_ids = tokenizer(' ' + candidate, add_special_tokens=False)['input_ids']
                ans_scores.append(score_candidate(model, prompt_ids, cand_ids))
            p = relative_preference(*ans_scores)
            scores.append({'id': case['id'], 'mode': case['mode'], 'condition': name,
                           'n_chunks': len(chunk_list), 'input_tokens': prompt_len,
                           'generated_answer': answer, **p})
            print(f"Q{case['id']} {name}: score A={p['normalized_pair_score_A']:.3f} | {answer[:80]}", flush=True)
            write_csv(output_dir / 'scores.csv', scores)
            write_csv(output_dir / 'attention.csv', attention)
    (output_dir / 'config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    print(f'Saved {len(scores)} conditions to {output_dir}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--retrievals', required=True)
    p.add_argument('--gold', required=True)
    p.add_argument('--mode', choices=('naive', 'hybrid'), default='naive')
    p.add_argument('--num-cases', type=int, default=2)
    p.add_argument('--max-chunks', type=int, default=5)
    p.add_argument('--chunk-chars', type=int, default=350)
    p.add_argument('--max-ablate', type=int, default=2)
    p.add_argument('--attention-tokens', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=32)
    p.add_argument('--max-input-tokens', type=int, default=1024)
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--output-dir', default='results/stage2')
    p.add_argument('--reconstruct-documents', action='store_true',
                   help='Use original ConfRAG document excerpts mapped by retrieved file_path; NOT exact chunks')
    p.add_argument('--inspect-only', action='store_true', help='Validate data structure without running model')
    args = p.parse_args()
    cases, stats = read_cases(args.retrievals, args.gold, args.mode, args.num_cases,
                              args.chunk_chars, args.max_chunks, args.reconstruct_documents)
    print('Input audit:', json.dumps(stats, indent=2))
    if args.inspect_only:
        if cases:
            print('First selected question:', cases[0]['id'])
            print('Retrieved ranks and IDs:', [(x['rank'], x['file_path']) for x in cases[0]['chunks']])
            print('Excerpt preview:', cases[0]['chunks'][0]['text'][:220])
            print('Evidence type:', cases[0]['evidence_type'])
        else:
            print('No usable text-bearing chunk lists. Need to inspect the actual LightRAG response format.')
        return
    if not cases:
        raise SystemExit('No usable cases. Run --inspect-only and inspect saved retrieval records first.')
    run(args, cases)

if __name__ == '__main__':
    main()
