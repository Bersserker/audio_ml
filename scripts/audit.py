"""Check independent submission, split, metric, training and notebook invariants."""
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts'


def main():
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
    split = pd.read_csv(OUT / 'split.csv')
    train, val = [split[split.split.eq(part)] for part in ['train', 'validation']]
    assert set(train.author_group).isdisjoint(val.author_group)
    assert set(train.filename).isdisjoint(val.filename)
    assert split.filename.is_unique
    targets = np.load(OUT / 'validation_targets.npy')
    assert targets.shape == (len(val), 234)
    valid = (targets.sum(0) > 0) & (targets.sum(0) < len(val))
    rows = []
    results = pd.read_csv(OUT / 'results.csv')
    for model in ['baseline', 'augmented', 'pretrained']:
        history = pd.read_csv(OUT / f'{model}_history.csv')
        config = json.loads((OUT / 'config.json').read_text())
        assert len(history) == config['epochs']
        predictions = np.load(OUT / f'{model}_validation.npy')
        auc = np.mean([roc_auc_score(targets[:, i], predictions[:, i]) for i in np.flatnonzero(valid)])
        record = results.set_index('model').loc[model]
        assert np.isclose(auc, record.validation_auc)
        assert np.isclose(auc, history.val_auc.max())
        submission = pd.read_csv(OUT / f'submission_{model}.csv')
        assert submission.shape == (792, 235)
        assert submission.columns.tolist() == sample.columns.tolist()
        assert submission.row_id.tolist() == sample.row_id.tolist()
        p = submission.iloc[:, 1:].to_numpy()
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        # Check there are 12 windows, ending at 5,...,60, for every soundscape.
        groups = submission.row_id.str.rsplit('_', n=1).str[0]
        ends = submission.row_id.str.rsplit('_', n=1).str[-1].astype(int)
        assert groups.nunique() == 66
        assert all(sorted(ends[groups.eq(group)]) == list(range(5, 61, 5)) for group in groups.unique())
        rows.append({'model': model, 'auc_recomputed': auc, 'epochs': len(history), 'submission_rows': len(submission)})
    notebook = nbformat.read(ROOT / 'bird_audio.ipynb', as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert all(cell.execution_count is not None for cell in code_cells), 'Unexecuted cell'
    assert not any(output.output_type == 'error' for cell in code_cells for output in cell.outputs)
    assert any('image/png' in output.get('data', {}) for cell in code_cells for output in cell.outputs)
    assert any('audio' in str(output.get('data', {}).get('text/html', '')) for cell in code_cells for output in cell.outputs)
    config = json.loads((OUT / 'config.json').read_text())
    gpu = json.loads((OUT / 'gpu_check.json').read_text()) if (OUT / 'gpu_check.json').exists() else {}
    if config.get('device') == 'cuda':
        assert gpu.get('cuda_available') and gpu.get('convolution_backward') == 'passed'
    report = {'checks': 'local_checks_passed', 'device': config.get('device', 'cpu'), 'gpu': gpu.get('gpu'), 'executed_code_cells': len(code_cells), 'train_records': len(train),
              'validation_records': len(val), 'evaluated_species': int(valid.sum()), 'models': rows,
              'kaggle_scores_available': (OUT / 'kaggle_scores.csv').exists()}
    (OUT / 'audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
