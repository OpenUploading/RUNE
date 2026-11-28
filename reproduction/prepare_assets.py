"""Download public inputs and create the local checkpoint expected by backbone.yaml."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request
import urllib.error


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def subject0_files(names, records):
    selected = []
    for record in records:
        prefix = f'{record.task}/derivatives/'
        stem = f'sub-{record.subject}_ses-{record.session}_task-{record.task}_run-{record.run}'
        events = prefix + 'events/' + stem + '_events.tsv'
        recordings = [n for n in names if n.startswith(prefix + 'serialised/' + stem + '_') and n.endswith('.h5')]
        if events not in names or len(recordings) != 1:
            raise ValueError(f'Official LibriBrain100 record missing or ambiguous: {record.run_key}')
        selected.extend([events, recordings[0]])
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='assets')
    p.add_argument('--subject0-revision', default=None,
                   help='Optional pnpl/LibriBrain revision; first run resolves main if omitted')
    a = p.parse_args()
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import torch
    import mne
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vendor/PNPL'))
    from libribrain100.manifest import RUN_RECORDS
    from libribrain100.constants import REPO_KEY_TO_ID

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    versions = json.loads(Path(__file__).with_name('source-versions.json').read_text())
    receipt = out / 'public-inputs.json'
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    api = HfApi()
    # Persist the resolved revision before downloading, so retries cannot mix revisions.
    requested = a.subject0_revision or previous.get('subject0_revision') or 'main'
    subject0_revision = api.dataset_info('pnpl/LibriBrain', revision=requested).sha
    if previous and previous['subject0_revision'] != subject0_revision:
        raise ValueError('Use a new output directory when changing the Subject 0 revision')
    source_files = api.list_repo_files('pnpl/LibriBrain', repo_type='dataset', revision=subject0_revision)
    records = [r for r in RUN_RECORDS if r.subject == '0']
    first_files = subject0_files(source_files, [r for r in records if REPO_KEY_TO_ID[r.repo] == 'pnpl/LibriBrain'])
    second_files = subject0_files(api.list_repo_files(versions['dataset'], repo_type='dataset',
        revision=versions['dataset_revision']), [r for r in records if REPO_KEY_TO_ID[r.repo] == versions['dataset']])
    if not first_files or not second_files:
        raise ValueError('The selected public revision has no Subject 0 serialized HDF5 recordings')
    record = dict(subject0_repo='pnpl/LibriBrain', subject0_revision=subject0_revision,
                  subject0_files=first_files, subject0_libribrain2_files=second_files, **versions)
    receipt.write_text(json.dumps(record, indent=2) + '\n')
    for name in first_files:
        hf_hub_download('pnpl/LibriBrain', name, repo_type='dataset', revision=subject0_revision,
                        local_dir=out / 'subject0/raw_data')
    for name in second_files:
        hf_hub_download(versions['dataset'], name, repo_type='dataset', revision=versions['dataset_revision'],
                        local_dir=out / 'subject0/raw_data')
    broad = json.loads(Path(__file__).with_name('broad-files.json').read_text())
    for name in broad:
        hf_hub_download(versions['dataset'], name, repo_type='dataset', revision=versions['dataset_revision'],
                        local_dir=out / 'broad/raw_data')
    # HDF5 releases omit sensor orientations. Read the same public FIF header
    # used in the experiment; XYZ positions alone cannot reconstruct directions.
    sensor_file = ('Sherlock2/derivatives/preproc/sub-0/ses-3/meg/'
                  'sub-0_ses-3_task-Sherlock2_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.fif')
    sensor_fif = hf_hub_download('pnpl/LibriBrain', sensor_file, repo_type='dataset',
                               revision=subject0_revision, local_dir=out / 'sensor-source')
    if digest(sensor_fif) != '5c433a7e377f8faef62c469f9a185920d6f37955dcd6cd94f1ba533744954110':
        raise ValueError('Sensor-source FIF checksum differs')
    info = mne.io.read_info(sensor_fif, verbose=False)
    sensors = [dict(ch_name=ch['ch_name'], loc=ch['loc'].tolist(), coil_type=int(ch['coil_type']))
               for ch in info['chs'] if ch['ch_name'].startswith('MEG')]
    if len(sensors) != 306 or any(not np.isfinite(ch['loc']).all() for ch in sensors):
        raise ValueError('Expected 306 finite MEG sensor locations and orientations')
    for root in ['subject0', 'broad']:
        (out / root / 'raw_data/meg_sensors_information.json').write_text(json.dumps(sensors) + '\n')

    original = hf_hub_download(versions['model_repo'], 'meg-xl-med-v2.ckpt',
        revision=versions['model_revision'], local_dir=out)
    if digest(original) != 'a8be0f06416bebcbea896db8bfdc8027ec25072a64b7e2ab925908dd6edfe88c':
        raise ValueError('Pinned MEG-XL checkpoint checksum differs')
    checkpoint = torch.load(original, map_location='cpu', weights_only=False)
    if checkpoint['hyper_parameters'].pop('debug_nan_checks', None) is not False:
        raise ValueError('Unexpected MEG-XL compatibility metadata')
    torch.save(checkpoint, out / 'meg-xl-med-v2-compatible.ckpt')
    del checkpoint

    tokenizer = out / 'biocodec_ckpt.pt'
    expected = 'b8b5c864bd92242a2aa70c414ab1abe23231772dc2f2e39a8f509fdded728af1'
    if not tokenizer.exists() or digest(tokenizer) != expected:
        relative = 'brainstorm/neuro_tokenizers/biocodec_ckpt.pt'
        base = 'neural-processing-lab/MEG-XL/' + versions['MEG-XL'] + '/' + relative
        temporary = tokenizer.with_suffix('.partial')
        for url in ['https://raw.githubusercontent.com/' + base,
                    'https://media.githubusercontent.com/media/' + base]:
            try:
                with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as target:
                    shutil.copyfileobj(response, target)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    continue
                raise
            if digest(temporary) == expected:
                temporary.replace(tokenizer)
                break
        else:
            raise ValueError('Public BioCodec download does not match the pinned checksum')
    snapshot_download('google-t5/t5-large', revision=versions['t5_revision'],
        allow_patterns=['config.json', 'model.safetensors', 'spiece.model', 'tokenizer*',
                        'special_tokens_map.json', 'generation_config.json'], local_dir=out / 't5-large')
    for name in ['config.json', 'model.safetensors', 'spiece.model']:
        if not (out / 't5-large' / name).is_file():
            raise FileNotFoundError('Missing T5 input: ' + name)
    print('Public inputs prepared in', out)
    print('Subject 0 resolved revision:', subject0_revision)


if __name__ == '__main__':
    main()
