import unittest
from load_documents import build_source_lookup, reconstructed_chunks, clean_excerpt

class ReconstructionTests(unittest.TestCase):
    def test_global_file_ids(self):
        rows = [{'id': 1, 'websites': [{'index': 1, 'content': 'first'}, {'index': 2, 'content': ''}]},
                {'id': 2, 'websites': [{'index': 4, 'content': 'second'}]}]
        lookup = build_source_lookup(rows)
        self.assertEqual(lookup['0']['index'], 1)
        self.assertEqual(lookup['1']['question_id'], '2')

    def test_order_preserved(self):
        lookup = {'0': {'question_id': '1', 'index': 1, 'content': 'Alpha'},
                  '1': {'question_id': '1', 'index': 2, 'content': 'Beta'}}
        result = reconstructed_chunks({'response': {'references': [{'file_path': '1'}, {'file_path': '0'}]}}, lookup)
        self.assertEqual([r['text'] for r in result], ['Beta', 'Alpha'])
        self.assertEqual([r['rank'] for r in result], [1, 2])

    def test_missing_ids_ignored_without_fabrication(self):
        self.assertEqual(reconstructed_chunks({'response': {'references': [{'file_path': '999'}]}}, {}), [])

    def test_markdown_cleanup(self):
        self.assertEqual(clean_excerpt('A ![image](http://example.com/image) B', 100), 'A B')

if __name__ == '__main__':
    unittest.main()
