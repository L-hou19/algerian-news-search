"""Exercise the published sample in an isolated directory."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from app import app, load_index


class SampleSearch(TestCase):
    def test_bilingual_results(self):
        root = Path(__file__).resolve().parent
        with TemporaryDirectory() as work:
            data = Path(work, 'data')
            data.mkdir()
            shutil.copy(root / 'examples/articles.jsonl', data)
            subprocess.run([sys.executable, str(root / 'indexer.py'), '--build',
                            '--presets', 'raw', 'norm'], cwd=work, check=True)
            previous = Path.cwd()
            try:
                os.chdir(work)
                load_index.cache_clear()
                with app.test_client() as client:
                    for lang, q in [('fr', 'Sétif'), ('ar', 'الشمسية')]:
                        for method in ['bm25', 'tfidf', 'boolean']:
                            with self.subTest(lang=lang, method=method):
                                result = client.get('/', query_string=dict(q=q, lang=lang, method=method))
                                self.assertEqual(result.status_code, 200)
                                self.assertIn(f'example.org/{lang}', result.get_data(as_text=True))
            finally:
                load_index.cache_clear()
                os.chdir(previous)


if __name__ == '__main__':
    main()
