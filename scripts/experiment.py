"""Original training and evaluation code. Embedded verbatim in the notebook."""
# %% Imports and reproducibility
import ast
import hashlib
import json
import math
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from IPython.display import Audio, Markdown, display
from scipy.signal import resample_poly
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from tqdm.auto import tqdm

@dataclass
class Config:
    seed: int = 42
    sample_rate: int = 32000
    seconds: int = 5
    n_fft: int = 1024
    hop_length: int = 320
    n_mels: int = 128
    max_per_species: int = 100
    validation_fraction: float = 0.2
    epochs: int = 8
    batch_size: int = 32
    learning_rate: float = 0.001
    threads: int = 4
    version: str = 'v1'
    architecture: str = 'frequency_preserving_cnn'
    positive_weight_cap: float = 10.0
    device: str = 'cuda'

CFG = Config(device=os.environ.get('AUDIO_DEVICE', 'cuda'))
ROOT = Path.cwd()
DATA = Path(os.environ.get('AUDIO_DATA_DIR', ROOT / 'data'))
if not DATA.exists():
    candidates = sorted(Path('/kaggle/input').glob('**/train.csv'))
    if len(candidates) != 1:
        raise RuntimeError('Set AUDIO_DATA_DIR to the directory containing train.csv')
    DATA = candidates[0].parent
OUT = ROOT / 'artifacts'
for directory in ['cache', 'figures', 'checkpoints']:
    (OUT / directory).mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'cache' / 'matplotlib'))
os.environ.setdefault('TORCH_HOME', str(OUT / 'cache' / 'torch'))
if CFG.device == 'cuda' and not torch.cuda.is_available():
    raise RuntimeError('CUDA requested but unavailable. Use the CUDA uv environment outside the device-restricted sandbox; AUDIO_DEVICE=cpu is an explicit fallback.')
DEVICE = torch.device(CFG.device)

def seed_everything(seed=CFG.seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(CFG.threads)
    torch.backends.cudnn.benchmark = False

seed_everything()
(OUT / 'config.json').write_text(json.dumps(asdict(CFG), indent=2))
print('Device:', DEVICE, '| torch:', torch.__version__)

# %% Data inspection and author split

def inspect_data():
    metadata = pd.read_csv(DATA / 'train.csv', dtype={'primary_label': str})
    sample = pd.read_csv(DATA / 'sample_submission.csv')
    species = sample.columns[1:].tolist()
    assert len(species) == 234 and sample.columns[0] == 'row_id'
    assert metadata.filename.is_unique
    assert set(metadata.primary_label) <= set(species)
    metadata['exists'] = [(DATA / 'train_audio' / p).is_file() for p in metadata.filename]
    assert metadata.exists.all(), 'Missing training recordings'
    info_cache = OUT / 'cache' / 'durations.csv'
    if info_cache.exists():
        info = pd.read_csv(info_cache)
        assert info.filename.tolist() == metadata.filename.tolist()
    else:
        def read_info(filename):
            value = sf.info(DATA / 'train_audio' / filename)
            return filename, value.duration, value.samplerate, value.channels
        with ThreadPoolExecutor(max_workers=8) as executor:
            rows = list(tqdm(executor.map(read_info, metadata.filename), total=len(metadata), desc='Audio headers'))
        info = pd.DataFrame(rows, columns=['filename', 'duration', 'sample_rate', 'channels'])
        info.to_csv(info_cache, index=False)
    metadata = metadata.merge(info, on='filename', validate='one_to_one')
    test_files = sorted((DATA / 'test_soundscapes').glob('*.ogg'))
    print({'recordings': len(metadata), 'primary_species': metadata.primary_label.nunique(),
           'output_species': len(species), 'test_files': len(test_files),
           'sample_submission_rows': len(sample),
           'unlabelled_soundscapes': len(list((DATA / 'train_soundscapes').glob('*.ogg')))})
    display(metadata[['duration', 'sample_rate', 'channels']].describe())
    counts = metadata.primary_label.value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    axes[0].bar(np.arange(len(counts)), counts.values)
    axes[0].set(xlabel='Виды, по убыванию числа записей', ylabel='Число записей', title='Дисбаланс классов')
    bins = np.geomspace(max(metadata.duration.min(), 1e-4), metadata.duration.max(), 70)
    axes[1].hist(metadata.duration, bins=bins, log=True)
    axes[1].set_xscale('log')
    axes[1].set(xlabel='Длительность, с (log)', ylabel='Число записей (log)', title='Длительности train_audio')
    fig.tight_layout(); fig.savefig(OUT / 'figures' / 'distributions.png', dpi=140); plt.show()
    return metadata, sample, species, test_files


def make_split(metadata):
    # Subsample whole recordings before splitting, independently of author and label outcomes.
    selected = pd.concat([g.sample(n=min(len(g), CFG.max_per_species), random_state=CFG.seed)
                          for _, g in metadata.groupby('primary_label', sort=True)], ignore_index=True)
    authors = selected.author.fillna('').astype(str).str.strip().str.casefold()
    # All unknown authors in one group: conservative treatment, no invented independent identities.
    selected['author_group'] = authors.mask(authors.eq(''), '__UNKNOWN_AUTHOR__')
    splitter = GroupShuffleSplit(n_splits=1, test_size=CFG.validation_fraction, random_state=CFG.seed)
    train_idx, val_idx = next(splitter.split(selected, groups=selected.author_group))
    selected['split'] = 'train'
    selected.loc[val_idx, 'split'] = 'validation'
    assert not set(selected.iloc[train_idx].author_group) & set(selected.iloc[val_idx].author_group)
    assert not set(selected.iloc[train_idx].filename) & set(selected.iloc[val_idx].filename)
    selected.to_csv(OUT / 'split.csv', index=False)
    fingerprint = hashlib.sha256(selected[['filename', 'split']].to_csv(index=False).encode()).hexdigest()
    (OUT / 'split.sha256').write_text(fingerprint)
    display(selected.groupby('split').agg(records=('filename', 'size'), authors=('author_group', 'nunique'),
                                         species=('primary_label', 'nunique')))
    print('Split SHA256:', fingerprint)
    return selected, train_idx, val_idx, fingerprint


def macro_auc(targets, probabilities, species):
    positives = targets.sum(axis=0)
    valid = (positives > 0) & (positives < len(targets))
    scores = np.full(len(species), np.nan)
    for i in np.flatnonzero(valid):
        scores[i] = roc_auc_score(targets[:, i], probabilities[:, i])
    table = pd.DataFrame({'species': species, 'auc': scores, 'validation_positives': positives.astype(int)})
    if not valid.any():
        raise ValueError('ROC-AUC undefined for every species')
    return float(scores[valid].mean()), table

# %% Audio, mel spectrograms and common features
MEL = torchaudio.transforms.MelSpectrogram(sample_rate=CFG.sample_rate, n_fft=CFG.n_fft,
    win_length=CFG.n_fft, hop_length=CFG.hop_length, n_mels=CFG.n_mels,
    f_min=20, f_max=CFG.sample_rate / 2, power=2, norm='slaney', mel_scale='slaney')


def read_audio(path, start=0.0, duration=None):
    with sf.SoundFile(path) as audio:
        sr = audio.samplerate
        audio.seek(min(int(start * sr), len(audio)))
        wave = audio.read(frames=-1 if duration is None else int(duration * sr), dtype='float32', always_2d=True).mean(axis=1)
    if sr != CFG.sample_rate:
        factor = math.gcd(sr, CFG.sample_rate)
        wave = resample_poly(wave, CFG.sample_rate // factor, sr // factor).astype(np.float32)
    return wave


def crop_recording(row):
    start = max(0, (float(row.duration) - CFG.seconds) / 2)
    wave = read_audio(DATA / 'train_audio' / row.filename, start, CFG.seconds)
    wave = np.pad(wave[:CFG.sample_rate * CFG.seconds], (0, max(0, CFG.sample_rate * CFG.seconds - len(wave))))
    return wave, start


def log_mel(wave):
    with torch.no_grad():
        power = MEL(torch.as_tensor(wave, dtype=torch.float32))
        db = 10 * torch.log10(power.clamp_min(1e-10))
        return (db - db.max()).clamp(-80, 0)


def mel_image(wave):
    image = (log_mel(wave) + 80) / 80
    return F.interpolate(image[None, None], size=(128, 256), mode='bilinear', align_corners=False)[0]


def show_audio(wave, title, filename):
    db = log_mel(wave).numpy()
    # True mel centre frequencies, rather than a falsely linear frequency extent.
    import librosa
    frequencies = librosa.mel_frequencies(n_mels=CFG.n_mels + 2, fmin=20, fmax=CFG.sample_rate / 2)[1:-1]
    times = np.arange(db.shape[1]) * CFG.hop_length / CFG.sample_rate
    fig, ax = plt.subplots(figsize=(13, 4))
    mesh = ax.pcolormesh(times, frequencies / 1000, db, shading='auto', vmin=-80, vmax=0, cmap='magma')
    ax.set(xlabel='Время, с', ylabel='Частота, кГц', title=title)
    fig.colorbar(mesh, ax=ax, label='дБ относительно максимума')
    fig.tight_layout(); fig.savefig(OUT / 'figures' / filename, dpi=140); plt.show()
    display(Audio(wave, rate=CFG.sample_rate))
    spectrum = np.abs(np.fft.rfft(wave)) ** 2
    freqs = np.fft.rfftfreq(len(wave), 1 / CFG.sample_rate)
    summary = {'duration_s': len(wave) / CFG.sample_rate,
               'rms': float(np.sqrt(np.mean(wave ** 2))),
               'energy_above_8khz_fraction': float(spectrum[freqs > 8000].sum() / max(spectrum.sum(), 1e-12))}
    print(title, summary)
    return summary


def build_features(selected, species, fingerprint):
    path = OUT / 'cache' / f'mel_{CFG.version}_{fingerprint[:12]}.npy'
    index = {label: i for i, label in enumerate(species)}
    y = np.zeros((len(selected), len(species)), dtype=np.float32)
    for i, row in enumerate(selected.itertuples()):
        labels = [row.primary_label] + [str(s) for s in ast.literal_eval(row.secondary_labels)]
        for label in labels:
            if label in index:
                y[i, index[label]] = 1
    if not path.exists():
        # One torch thread per worker avoids nested OpenMP oversubscription.
        torch.set_num_threads(1)
        array = np.lib.format.open_memmap(path.with_suffix('.partial.npy'), mode='w+', dtype='float16',
                                         shape=(len(selected), 1, 128, 256))
        def process(row):
            wave, _ = crop_recording(row)
            return mel_image(wave).numpy().astype(np.float16)
        try:
            with ThreadPoolExecutor(max_workers=4) as executor:
                for i, feature in enumerate(tqdm(executor.map(process, selected.itertuples()), total=len(selected), desc='Log-mel cache')):
                    array[i] = feature
            array.flush(); del array
            path.with_suffix('.partial.npy').rename(path)
        finally:
            torch.set_num_threads(CFG.threads)
    x = torch.from_numpy(np.load(path).astype(np.float32))
    assert x.shape == (len(selected), 1, 128, 256) and torch.isfinite(x).all()
    return x, torch.from_numpy(y)

# %% Models and augmentation
class SmallCNN(nn.Module):
    def __init__(self, outputs=234):
        super().__init__()
        layers = []
        previous = 1
        for width in [16, 32, 64, 96]:
            layers.extend([nn.Conv2d(previous, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(), nn.AvgPool2d(2)])
            previous = width
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((8, 1)), nn.Flatten())
        self.classifier = nn.Linear(previous * 8, outputs)

    def forward(self, x):
        return self.classifier(self.encoder(x))


def spec_augment(x):
    x = x.clone()
    # Mask with 0.0: the floor of the [0,1] log-mel image, before normalization.
    for _ in range(2):
        width = int(torch.randint(0, 17, ()).item())
        start = int(torch.randint(0, x.shape[-2] - width + 1, ()).item())
        x[:, :, start:start + width, :] = 0
        width = int(torch.randint(0, 33, ()).item())
        start = int(torch.randint(0, x.shape[-1] - width + 1, ()).item())
        x[:, :, :, start:start + width] = 0
    return x


def mixup(x, y):
    lam = float(np.random.beta(0.4, 0.4))
    permutation = torch.randperm(len(x), device=x.device)
    return lam * x + (1 - lam) * x[permutation], lam * y + (1 - lam) * y[permutation]


class FrozenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Prefer the verified existing local weight file; use official download otherwise.
        local = Path.home() / '.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth'
        self.model = efficientnet_b0(weights=None)
        if local.exists():
            assert hashlib.sha256(local.read_bytes()).hexdigest().startswith('7f5810bc')
            self.model.load_state_dict(torch.load(local, map_location='cpu', weights_only=True))
        else:
            self.model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.model.classifier = nn.Identity()
        self.model.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.eval()

    def forward(self, x):
        # Entire mel image resized to 224 square, repeated over RGB, ImageNet normalization.
        x = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False).repeat(1, 3, 1, 1)
        return self.model((x - self.mean) / self.std)


def extract_embeddings(encoder, x, fingerprint):
    path = OUT / 'cache' / f'efficientnet_b0_{CFG.version}_{fingerprint[:12]}.npy'
    start = time.perf_counter()
    timing_path = path.with_suffix('.timing.json')
    if path.exists():
        if not timing_path.exists():
            raise RuntimeError(f'Missing original extraction timing: {timing_path}')
        original_seconds = json.loads(timing_path.read_text())['extraction_seconds']
        return torch.from_numpy(np.load(path)), original_seconds
    encoder.eval().to(DEVICE)
    result = []
    with torch.inference_mode():
        for (batch,) in tqdm(DataLoader(TensorDataset(x), batch_size=CFG.batch_size), desc='ImageNet encoder'):
            result.append(encoder(batch.to(DEVICE)).cpu().numpy())
    embeddings = np.concatenate(result).astype(np.float32)
    np.save(path, embeddings)
    elapsed = time.perf_counter() - start
    timing_path.write_text(json.dumps({'extraction_seconds': elapsed}, indent=2))
    return torch.from_numpy(embeddings), elapsed

# %% Original training and prediction loop

def run_training(name, model, x, y, train_idx, val_idx, species, augment=False, preprocessing_seconds=0., encoder_parameters=0):
    seed_everything()
    # Model must have been constructed AFTER seed reset at the call site as well.
    model = model.to(DEVICE)
    generator = torch.Generator().manual_seed(CFG.seed)
    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]), batch_size=CFG.batch_size,
                              shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(TensorDataset(x[val_idx], y[val_idx]), batch_size=CFG.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.learning_rate, weight_decay=1e-4)
    positives = y[train_idx].sum(0)
    pos_weight = ((len(train_idx) - positives) / positives.clamp_min(1)).sqrt().clamp(1, CFG.positive_weight_cap)
    pos_weight[positives == 0] = 1
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(DEVICE))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.epochs)
    history, best_auc = [], -np.inf
    start = time.perf_counter()
    checkpoint = OUT / 'checkpoints' / f'{name}.pt'
    for epoch in range(1, CFG.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss, count = 0., 0
        for batch, target in train_loader:
            batch, target = batch.to(DEVICE), target.to(DEVICE)
            if augment:
                batch, target = mixup(spec_augment(batch), target)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch); count += len(batch)
        model.eval()
        val_loss, predictions = 0., []
        with torch.inference_mode():
            for batch, target in val_loader:
                logits = model(batch.to(DEVICE))
                val_loss += criterion(logits, target.to(DEVICE)).item() * len(batch)
                predictions.append(logits.sigmoid().cpu().numpy())
        probabilities = np.concatenate(predictions)
        auc, per_species = macro_auc(y[val_idx].numpy(), probabilities, species)
        row = dict(epoch=epoch, train_loss=train_loss / count, val_loss=val_loss / len(val_idx), val_auc=auc,
                   seconds=time.perf_counter() - epoch_start)
        history.append(row)
        print(name, row, flush=True)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            torch.save(model.state_dict(), checkpoint)
            np.save(OUT / f'{name}_validation.npy', probabilities)
            per_species.to_csv(OUT / f'{name}_per_species.csv', index=False)
        pd.DataFrame(history).to_csv(OUT / f'{name}_history.csv', index=False)
        scheduler.step()
    seconds = time.perf_counter() - start
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    model.eval()
    result = dict(model=name, parameters=sum(p.numel() for p in model.parameters()) + encoder_parameters,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  training_seconds=seconds, preprocessing_seconds=preprocessing_seconds,
                  total_seconds=seconds + preprocessing_seconds, best_epoch=best_epoch, validation_auc=best_auc,
                  evaluated_species=int(per_species.auc.notna().sum()), public_score=None)
    (OUT / f'{name}_result.json').write_text(json.dumps(result, indent=2))
    return model, result


def predict(model, x):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for (batch,) in DataLoader(TensorDataset(x), batch_size=CFG.batch_size):
            outputs.append(model(batch.to(DEVICE)).sigmoid().cpu().numpy())
    return np.concatenate(outputs)


def test_features(test_files):
    rows, features = [], []
    for path in tqdm(test_files, desc='Test windows'):
        wave = read_audio(path)
        assert abs(len(wave) / CFG.sample_rate - 60) < .1, path
        for end in range(5, 61, 5):
            crop = wave[(end - 5) * CFG.sample_rate:end * CFG.sample_rate]
            crop = np.pad(crop, (0, CFG.sample_rate * 5 - len(crop)))
            rows.append(f'{path.stem}_{end}')
            features.append(mel_image(crop))
    assert len(rows) == 792 and len(set(rows)) == 792
    return rows, torch.stack(features)


def write_submission(name, probabilities, row_ids, sample):
    submission = pd.DataFrame(probabilities, columns=sample.columns[1:])
    submission.insert(0, 'row_id', row_ids)
    assert submission.shape == (792, 235)
    assert submission.columns.tolist() == sample.columns.tolist()
    assert submission.row_id.is_unique
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
    # Some competition packages ship a larger sample template. Never fabricate its extra rows.
    if set(sample.row_id) == set(row_ids):
        submission = submission.set_index('row_id').loc[sample.row_id].reset_index()
    submission.to_csv(OUT / f'submission_{name}.csv', index=False)
    print('Saved', name, submission.shape)
    return submission

# %% Results, error selection and evidence-based report

def results_and_plots(results, selected, species):
    table = pd.DataFrame(results)
    table['excluded_species'] = len(species) - table.evaluated_species
    score_path = OUT / 'kaggle_scores.csv'
    if score_path.exists():
        scores = pd.read_csv(score_path)
        mapping = scores.set_index('model').public_score
        table['public_score'] = table.model.map(mapping)
    table.to_csv(OUT / 'results.csv', index=False)
    display(table.assign(public_score=table.public_score.fillna('не отправлена')))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for name in table.model:
        h = pd.read_csv(OUT / f'{name}_history.csv')
        axes[0].plot(h.epoch, h.train_loss, label=name)
        axes[1].plot(h.epoch, h.val_loss, label=name)
        axes[2].plot(h.epoch, h.val_auc, label=name)
    for ax, title in zip(axes, ['Train BCE', 'Validation BCE', 'Validation macro ROC-AUC']):
        ax.set(xlabel='Эпоха', title=title); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(OUT / 'figures' / 'learning_curves.png', dpi=140); plt.show()
    best = table.loc[table.validation_auc.idxmax(), 'model']
    per_species = pd.read_csv(OUT / f'{best}_per_species.csv', dtype={'species': str})
    train = selected[selected.split.eq('train')]
    per_species['train_records'] = per_species.species.map(train.primary_label.value_counts()).fillna(0).astype(int)
    positive_counts = {label: 0 for label in species}
    for row in train.itertuples():
        labels = {row.primary_label, *[str(label) for label in ast.literal_eval(row.secondary_labels)]}
        for label in labels:
            if label in positive_counts:
                positive_counts[label] += 1
    per_species['train_positive_records'] = per_species.species.map(positive_counts).astype(int)
    names = selected.drop_duplicates('primary_label').set_index('primary_label').common_name
    per_species['common_name'] = per_species.species.map(names)
    per_species.to_csv(OUT / 'species_analysis.csv', index=False)
    eligible = per_species.dropna(subset=['auc'])
    print('Best and worst species (estimates for rare positives are unstable):')
    display(pd.concat([eligible.nlargest(10, 'auc'), eligible.nsmallest(10, 'auc')]))
    correlation = spearmanr(eligible.train_records, eligible.auc)
    print('Spearman count/AUC:', correlation)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(eligible.train_records, eligible.auc, alpha=.5)
    ax.set(xlabel='Число train-записей с primary label', ylabel='Validation ROC-AUC', title=f'{best}: количество и качество')
    fig.tight_layout(); fig.savefig(OUT / 'figures' / 'count_vs_auc.png', dpi=140); plt.show()
    return table, best, per_species, correlation


def examine_error(best, selected, val_idx, y, species):
    probabilities = np.load(OUT / f'{best}_validation.npy')
    target = y[val_idx].numpy()
    # A concrete ranking error: annotated primary species is ranked below an unannotated species.
    primary_indices = np.array([species.index(label) for label in selected.iloc[val_idx].primary_label])
    primary_probability = probabilities[np.arange(len(val_idx)), primary_indices]
    unannotated = np.where(target == 0, probabilities, -1)
    margin = unannotated.max(axis=1) - primary_probability
    position = int(margin.argmax())
    row = selected.iloc[val_idx[position]]
    wave, start = crop_recording(row)
    summary = show_audio(wave, f'Validation: {row.filename}; start={start:.2f} s', 'validation_error.png')
    ranking = np.argsort(probabilities[position])[::-1][:10]
    detail = pd.DataFrame({'species': [species[i] for i in ranking],
                           'probability': probabilities[position, ranking], 'annotated': target[position, ranking]})
    display(detail)
    visual_note = ''
    if row.filename == 'greant1/iNat1289860.ogg' and abs(start - 9.673) < .001:
        visual_note = ('На спектрограмме почти всё окно занимает полоса около 4,5–6,5 кГц. '
                       'Ниже 1 кГц видна последовательность коротких изогнутых тональных сигналов. '
                       'Около 4,3–4,6 с появляется яркий нисходящий элемент примерно от 5 до 4 кГц '
                       'и кратковременная энергия на более высоких частотах. '
                       'Одновременность полос не устанавливает число животных: это могут быть разные источники или гармоники. '
                       'Это визуальные наблюдения; идентичность голоса по ним не подтверждена.')
        display(Markdown(visual_note))
    record = dict(filename=row.filename, start_seconds=start, primary_label=row.primary_label,
                  primary_probability=float(primary_probability[position]),
                  top_species=species[int(ranking[0])], top_probability=float(probabilities[position, ranking[0]]),
                  author=str(row.author), summary=summary, visual_observations=visual_note)
    (OUT / 'error_example.json').write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return record


def render_analysis(table, best, per_species, correlation, error, audio_summaries):
    scores = table.set_index('model').validation_auc
    gain_aug = scores['augmented'] - scores['baseline']
    gain_pre = scores['pretrained'] - scores['baseline']
    winner = 'аугментации' if gain_aug > gain_pre else 'предобученный энкодер'
    comparison = (f'В этом запуске по validation больше помогли **{winner}**.'
                  if max(gain_aug, gain_pre) > 0 else
                  f'Ни одно улучшение не превысило базу; лучший из двух вариантов — **{winner}**, но прирост относительно базы отсутствует.')
    if abs(gain_aug - gain_pre) < 0.001:
        comparison = ('Оба улучшения дали почти одинаковый AUC; ни одно не превысило базу.'
                      if max(gain_aug, gain_pre) <= 0 else
                      'Оба улучшения дали почти одинаковый AUC; устойчивое превосходство одного не установлено.')
    comparison += f' Разница между улучшениями — {abs(gain_aug - gain_pre):.6f} AUC; другие seed не проверялись.'
    augmentation_interpretation = (
        'Пакет аугментаций не дал прироста за фиксированные 8 эпох. Маски могут скрывать короткий целевой сигнал, а mixup усложняет обучение на уже неполных secondary labels; возможно, нужен больший бюджет или более слабые маски. Это гипотезы: без отдельной абляции нельзя приписать эффект одному методу.'
        if gain_aug <= 0 else
        'Положительный эффект пакета согласуется с уменьшением зависимости от отдельных частотных и временных деталей. Однако SpecAugment и mixup проверены вместе, поэтому вклад каждого метода не установлен.')
    encoder_interpretation = (
        'Замороженный фотоэнкодер и линейная голова в этом бюджете не превысили специализированную CNN: перенос между фотографиями и спектрограммами ограничен, а признаки не адаптируются к аудио. Разморозка энкодера могла бы изменить результат, но здесь она не проверялась.'
        if gain_pre <= 0 else
        'Предобученные признаки оказались полезны даже без разморозки энкодера. По этому сравнению нельзя отделить эффект весов ImageNet от различий архитектуры и ёмкости.')
    next_experiment = (
        'Повторить CNN + SpecAugment без mixup, сохранив прежние маски, списки записей, разбиение, seed, оптимизатор и число эпох. Пакет двух методов уступил базе, поэтому такая абляция проверит, связан ли проигрыш с добавлением mixup. Сравнить macro AUC и изменения AUC по видам с базой и исходным пакетом; остальные методы не добавлять.'
        if gain_aug <= 0 else
        'Добавить наложение случайного фона из неразмеченных train_soundscapes к лучшей модели при неизменных списках train/validation, seed, числе эпох и остальных настройках. Это прямо проверяет адаптацию к фону Пантанала. Сравнить macro AUC и изменения AUC по видам; разметку soundscapes не использовать.')
    eligible = per_species.dropna(subset=['auc'])
    strongest = eligible.nlargest(3, 'auc')
    weakest = eligible.nsmallest(3, 'auc')
    def describe(frame):
        return '; '.join(f"{r.species} ({r.common_name}): AUC {r.auc:.3f}, train primary={r.train_records}, train primary/secondary={r.train_positive_records}, val+={r.validation_positives}" for r in frame.itertuples())
    public = table.dropna(subset=['public_score'])
    public_text = ('Public score ещё не получен: отправки требуют доступа к учебному соревнованию. '
                   'Численное сравнение с validation пока невозможно.')
    if len(public):
        public_text = '; '.join(f"{r.model}: validation={r.validation_auc:.4f}, Public={r.public_score:.4f}, разность Public−validation={r.public_score-r.validation_auc:+.4f}" for r in public.itertuples())
    text = f'''# Анализ фактического запуска

1. **Аугментации или предобучение.** База: {scores['baseline']:.6f}; SpecAugment + mixup: {scores['augmented']:.6f} (Δ={gain_aug:+.6f}); EfficientNet-B0 ImageNet с замороженным энкодером: {scores['pretrained']:.6f} (Δ={gain_pre:+.6f}). {comparison} Без Public score это ещё не доказывает лучший перенос на природные записи. Это вывод для одной подвыборки, одного seed и бюджета {CFG.epochs} эпох, без оценки статистической неопределённости. Архитектуры и число обучаемых параметров различаются, поэтому результат сравнивает два практических способа улучшения, а не изолирует причинный эффект одной инициализации. {augmentation_interpretation} {encoder_interpretation}

2. **Validation и Public.** Во всех прогонах AUC определён для {int(table.evaluated_species.iloc[0])} из {len(per_species)} выходных видов; {int(table.excluded_species.iloc[0])} исключён из среднего из-за отсутствия одного из двух классов в validation. {public_text} Группировка по авторам уменьшает утечку акустики оборудования, мест и привычек записи. Но клипы с целевым голосом и слабой меткой целой записи отличаются от непрерывных многоголосых записей Пантанала: другие фон, расстояние, плотность событий, доли видов и точность временных меток. Потому даже честная validation не гарантирует совпадения с Kaggle.

3. **Виды и количество данных.** Для лучшей модели {best} лучшие: {describe(strongest)}. Худшие: {describe(weakest)}. Корреляция Спирмена между числом primary train-записей и AUC: {float(correlation.statistic):.3f}, p={float(correlation.pvalue):.3g}. Это наблюдаемая связь, а не доказательство причинности; ограничение до {CFG.max_per_species} записей на вид сужает диапазон количества. При одном-двух положительных примерах AUC нестабилен. Корреляция использует число primary train-записей; в таблице отдельно показано число записей с primary или secondary label. Из-за группировки редкий вид может целиком оказаться в validation: в этом прогоне {int((per_species.train_records == 0).sum())} выходных классов не имеет primary train-записей, из них {int(((per_species.train_positive_records == 0) & per_species.auc.notna()).sum())} оцениваемых классов вообще не имеет положительных train-меток. Их AUC включён в среднее без исключения, поскольку в validation есть оба класса.

4. **Ошибка на конкретном фрагменте.** Файл `{error['filename']}`, начало {error['start_seconds']:.2f} с. Вероятность primary label `{error['primary_label']}` — {error['primary_probability']:.4f}; первый по вероятности вид `{error['top_species']}` — {error['top_probability']:.4f}. Это ошибка ранжирования относительно доступной разметки, а не утверждение о фактическом отсутствии другого животного. Метка относится ко всей записи: нужный голос мог не попасть в центральные 5 секунд. Плеер, спектрограмма и топ-10 приведены выше. {error.get('visual_observations', '')} Доля энергии выше 8 кГц в этом фрагменте — {error['summary']['energy_above_8khz_fraction']:.2%}. Прослушивание человеком и описание слышимого нужно дополнить после запуска; автоматические вычисления не подтверждают идентичность голоса.

5. **Ограничение 16 кГц.** Частота Найквиста — 8 кГц. Корректный ресемплинг фильтрует более высокие частоты, иначе они дают алиасинг. Это может ухудшить распознавание насекомых с высокочастотной стридуляцией и птиц с тонкими высокими позывками; конкретный эффект зависит от спектра голоса, а не только от таксономии. В показанном train-примере выше 8 кГц находится {audio_summaries[0]['energy_above_8khz_fraction']:.2%} энергии, в test-примере — {audio_summaries[1]['energy_above_8khz_fraction']:.2%}. Эти доли включают фон и не доказывают, что высокочастотная энергия принадлежит определённому виду. Здесь выбран SR=32 кГц, сохраняющий частоты до 16 кГц; HuBERT и Whisper не использовались.

6. **Следующий эксперимент.** {next_experiment}

**Ограничения выполнения.** Итоговый прогон выполнен на CUDA GPU; исходный CPU-прогон сохранён отдельно и не смешивается с этим сравнением. Из-за ограничения времени эксперимента выборка ограничена {CFG.max_per_species} записями на вид до группового разбиения. Для сопоставимости используется один фиксированный центральный 5-секундный фрагмент на запись; это ускоряет расчёт, но не охватывает все события. Изображения mel фиксированы для всех моделей. Энкодер ImageNet заморожен, его извлечение признаков учтено отдельной колонкой времени и в total_seconds; общий log-mel кэш готовится один раз. Public/Private не выдумывались. Прослушивание и итоговый текст следует проверить и дополнить своими словами перед сдачей.
'''
    (OUT / 'analysis.txt').write_text(text)
    display(Markdown(text))
    return text
