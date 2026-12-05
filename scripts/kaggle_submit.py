"""Submit actual experiment CSVs and retrieve real Kaggle scores.

No credentials are embedded or printed. Rules must be accepted in the account first.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--competition', required=True, help='Exact competition slug, not a guessed BirdCLEF slug')
    parser.add_argument('--submit', action='store_true', help='Upload baseline and best validation model')
    parser.add_argument('--refresh-scores', action='store_true')
    parser.add_argument('--prepare-notebook', action='store_true')
    parser.add_argument('--push-notebook', action='store_true')
    parser.add_argument('--username', default=os.environ.get('KAGGLE_USERNAME'))
    args = parser.parse_args()
    if not any([args.submit, args.refresh_scores, args.prepare_notebook, args.push_notebook]):
        parser.error('Choose an action')
    if args.prepare_notebook or args.push_notebook:
        if not args.username:
            parser.error('--username is required for a Kaggle Notebook')
        folder = OUT / 'kaggle'
        folder.mkdir(exist_ok=True)
        notebook = nbformat.read(ROOT / 'bird_audio.ipynb', as_version=4)
        notebook.cells[0].source = f'KAGGLE_USERNAME = {args.username!r}\nCOMPETITION = {args.competition!r}\nprint(KAGGLE_USERNAME, COMPETITION)'
        # Avoid stale placeholder output in the uploaded copy.
        notebook.cells[0].outputs = []
        notebook.cells[0].execution_count = None
        nbformat.write(notebook, folder / 'bird_audio.ipynb')
        metadata = {'id': f'{args.username}/pantanal-audio-experiments',
                    'title': 'Pantanal Audio Experiments', 'code_file': 'bird_audio.ipynb',
                    'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
                    'enable_gpu': True, 'enable_internet': True, 'dataset_sources': [],
                    'competition_sources': [args.competition], 'kernel_sources': []}
        (folder / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
        print('Prepared private GPU Notebook:', folder)
    if not (args.submit or args.refresh_scores or args.push_notebook):
        return
    config_dir = Path(os.environ.get('KAGGLE_CONFIG_DIR', str(Path.home() / '.kaggle')))
    available = bool(os.environ.get('KAGGLE_API_TOKEN') or
                     (os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY')) or
                     (config_dir / 'kaggle.json').exists())
    if not available:
        raise SystemExit('Kaggle credentials unavailable. Configure API access locally; do not put secrets in the notebook or chat.')
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    if args.push_notebook:
        response = api.kernels_push(str(OUT / 'kaggle'))
        print('Notebook push:', response)
    if args.submit:
        table = pd.read_csv(OUT / 'results.csv')
        best = table.loc[table.validation_auc.idxmax(), 'model']
        other = best if best != 'baseline' else table[table.model.ne('baseline')].sort_values('validation_auc').iloc[-1].model
        existing = api.competition_submissions(args.competition, page_size=100) or []
        manifest = []
        for model in ['baseline', other]:
            path = OUT / f'submission_{model}.csv'
            assert path.exists(), path
            # Retry-safe by content: a CUDA rerun may legitimately reuse the filename.
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            if any(s.file_name == path.name and f'sha256:{digest}' in (s.description or '') for s in existing):
                print('Already submitted identical content:', path.name)
                continue
            message = f'Controlled experiment: {model}; seed 42, 8 epochs, author-group validation; sha256:{digest}'
            response = api.competition_submit(str(path), message, args.competition)
            manifest.append({'model': model, 'filename': path.name, 'response': str(response)})
            print('Submitted:', path.name, response)
        (OUT / 'kaggle_submission_receipts.json').write_text(json.dumps(manifest, indent=2))
    if args.refresh_scores:
        submissions = api.competition_submissions(args.competition, page_size=100) or []
        rows = []
        for submission in submissions:
            filename = submission.file_name or ''
            if not filename.startswith('submission_'):
                continue
            score = submission.public_score
            try:
                score = float(score)
            except (TypeError, ValueError):
                continue
            rows.append({'model': filename.removeprefix('submission_').removesuffix('.csv'),
                         'public_score': score, 'status': str(submission.status),
                         'submission_id': getattr(submission, 'ref', None)})
        if rows:
            scores = pd.DataFrame(rows).drop_duplicates('model', keep='first')
            scores.to_csv(OUT / 'kaggle_scores.csv', index=False)
            table = pd.read_csv(OUT / 'results.csv')
            table['public_score'] = table.model.map(scores.set_index('model').public_score)
            table.to_csv(OUT / 'results.csv', index=False)
            print(table.to_string(index=False))
            print('Refresh notebook result/analysis cells to include the new Public scores in saved outputs.')
        else:
            print('No scored experiment submissions yet; scores were not fabricated.')


if __name__ == '__main__':
    main()
