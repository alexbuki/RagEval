import unittest
from unittest.mock import Mock
from analyze_retrieval import gold_pairs, extract_chunks, conditions, prompt_with_spans, token_positions

class Stage2Tests(unittest.TestCase):
    def test_conflict_selection(self):
        row = {'contradicts': True, 'answers': [
            {'answer': 'a', 'index': [1, 2]}, {'answer': 'b', 'index': [3]}]}
        self.assertEqual(gold_pairs(row), ('a', 'b'))
        row['contradicts'] = False
        self.assertIsNone(gold_pairs(row))

    def test_retrieval_rejects_ids_without_content(self):
        self.assertEqual(extract_chunks({'response': {'references': [{'file_path': '1'}]}}), [])
        chunks = extract_chunks({'response': {'references': [
            {'file_path': '1', 'content': 'Alpha'}, {'file_path': '2', 'text': 'Beta'}]}})
        self.assertEqual([r['text'] for r in chunks], ['Alpha', 'Beta'])

    def test_conditions(self):
        chunks = [{'rank': i, 'text': str(i)} for i in range(1, 4)]
        trials = conditions(chunks, 2)
        self.assertEqual([x['rank'] for x in trials['reversed']], [3, 2, 1])
        self.assertEqual([x['rank'] for x in trials['without_rank_1']], [2, 3])

    def test_prompt_spans(self):
        t = Mock()
        t.apply_chat_template.side_effect = lambda m, **kw: m[1]['content']
        text, spans = prompt_with_spans(t, 'Question?', [{'text': 'Alpha'}, {'text': 'Beta'}])
        self.assertEqual([text[slice(*s)] for s in spans], ['Alpha', 'Beta'])
        self.assertEqual(token_positions([(0, 5), (5, 10)], (4, 9)), [0, 1])

if __name__ == '__main__':
    unittest.main()
