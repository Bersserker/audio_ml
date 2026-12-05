"""Re-execute report cells from actual cached artifacts, preserving training outputs.

Also syncs embedded original definitions with scripts/experiment.py. No training
results or notebook outputs are manufactured; display cells run in a new kernel.
"""
import json
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

root = Path(__file__).resolve().parents[1]
os.chdir(root)
for name, suffix in [('MPLCONFIGDIR', 'matplotlib'), ('IPYTHONDIR', 'ipython'), ('JUPYTER_RUNTIME_DIR', 'jupyter')]:
    os.environ.setdefault(name, str(root / 'artifacts/cache' / suffix))
path = root / 'bird_audio.ipynb'
nb = nbformat.read(path, as_version=4)
sections = (root / 'scripts/experiment.py').read_text().split('# %% ')[1:]
definition_indices = []
for section in sections:
    title, body = section.split('\n', 1)
    heading_index = next(i for i, c in enumerate(nb.cells) if c.cell_type == 'markdown' and c.source == '## ' + title)
    index = heading_index + 1
    nb.cells[index].source = body.strip()
    definition_indices.append(index)
# Verified visual observations from the saved spectrograms; no listening claim.
observation = next(c for c in nb.cells if c.cell_type == 'markdown' and c.source.startswith('**Наблюдения'))
observation.source = '''**Наблюдения по спектрограммам.** Train-пример длится 18,024 с: видны полосы около 4–6 кГц и широкополосная энергия выше, заметное затухание примерно после 14 с. В тестовой минуте яркие полосы около 4–5 и 6–7 кГц продолжаются почти всю запись; присутствует широкополосный фон. Одновременные полосы сами по себе не доказывают присутствие нескольких видов: это могут быть гармоники одного сигнала. Исходный RMS теста 0,04381 против 0,01442 у train, примерно в 3,04 раза больше (9,65 дБ). Нормализованные плееры могут скрывать эту разницу. Выше 8 кГц находится 7,78% энергии train-примера и 0,63% тестового.

**Прослушивание.** Плееры сохраняются в ноутбуке. Перед сдачей самостоятельно описать слышимые голоса, шум и одновременность сигналов. По одной спектрограмме нельзя достоверно назвать звучащий вид; визуальный анализ не выдаётся за прослушивание.'''
eda_index = next(i for i,c in enumerate(nb.cells) if c.cell_type == 'code' and c.source.startswith('metadata, sample, species, test_files ='))
audio_index = next(i for i,c in enumerate(nb.cells) if c.cell_type == 'code' and c.source.startswith('train_example ='))
report_index = next(i for i,c in enumerate(nb.cells) if c.cell_type == 'code' and c.source.startswith('results = ['))
error_index = next(i for i,c in enumerate(nb.cells) if c.cell_type == 'code' and c.source.startswith('error = examine_error'))
analysis_index = next(i for i,c in enumerate(nb.cells) if c.cell_type == 'code' and c.source.startswith('analysis = render_analysis'))
setup = nbformat.v4.new_code_cell('''selected = pd.read_csv(OUT / 'split.csv', dtype={'primary_label':str})
species = pd.read_csv(DATA / 'sample_submission.csv', nrows=0).columns[1:].tolist()
results = [json.loads((OUT / f'{name}_result.json').read_text()) for name in ['baseline','augmented','pretrained']]
baseline_result, augmented_result, pretrained_result = results
error = json.loads((OUT / 'error_example.json').read_text())
val_idx = np.flatnonzero(selected.split.eq('validation').to_numpy())
y = torch.zeros((len(selected), len(species)), dtype=torch.float32)
label_index = {label:i for i,label in enumerate(species)}
for i,row in enumerate(selected.itertuples()):
    for label in [row.primary_label, *[str(v) for v in ast.literal_eval(row.secondary_labels)]]:
        if label in label_index:
            y[i,label_index[label]] = 1
assert np.array_equal(y[val_idx].numpy(), np.load(OUT / 'validation_targets.npy'))
metadata = pd.read_csv(DATA / 'train.csv', dtype={'primary_label':str})
train_wave = read_audio(DATA / 'train_audio' / metadata.iloc[0].filename)
test_wave = read_audio(sorted((DATA / 'test_soundscapes').glob('*.ogg'))[0])
audio_summaries = []
for wave in [train_wave, test_wave]:
    spectrum = np.abs(np.fft.rfft(wave)) ** 2
    frequencies = np.fft.rfftfreq(len(wave), 1 / CFG.sample_rate)
    audio_summaries.append({'energy_above_8khz_fraction':float(spectrum[frequencies > 8000].sum() / spectrum.sum())})
''')
scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(nb.cells[i].source) for i in definition_indices] +
                                 [nbformat.v4.new_code_cell(nb.cells[eda_index].source), nbformat.v4.new_code_cell(nb.cells[audio_index].source), setup, nbformat.v4.new_code_cell(nb.cells[report_index].source), nbformat.v4.new_code_cell(nb.cells[error_index].source), nbformat.v4.new_code_cell(nb.cells[analysis_index].source)])
client = NotebookClient(scratch, timeout=None, resources={'metadata': {'path':str(root)}})
client.km = KernelManager(kernel_name='python3')
client.km.kernel_spec.argv = [str(root / '.venv/bin/python'), '-m', 'ipykernel_launcher', '-f', '{connection_file}']
with client.setup_kernel():
    for i, cell in enumerate(scratch.cells):
        print('Refresh cell', i + 1, flush=True)
        client.execute_cell(cell, i)
for original, executed in zip(definition_indices, scratch.cells):
    nb.cells[original].execution_count = executed.execution_count
    nb.cells[original].outputs = executed.outputs
for original, executed in [(eda_index, scratch.cells[-6]), (audio_index, scratch.cells[-5]), (report_index, scratch.cells[-3]), (error_index, scratch.cells[-2]), (analysis_index, scratch.cells[-1])]:
    nb.cells[original].execution_count = executed.execution_count
    nb.cells[original].outputs = executed.outputs
nbformat.write(nb, path)
print('Refreshed actual report outputs; preserved original training/inference outputs.')
