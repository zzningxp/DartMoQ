from pyexpat import model
import os
import subprocess

import numpy as np
import torch

from datasets import load_dataset
# import os
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# os.environ['HF_DATASETS_OFFLINE'] = '1'
# os.environ['HF_DATASETS_DOWNLOAD_MODE'] = 'reuse_dataset_if_exists'


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)


def get_git_hash() -> str:
    """Get git HEAD hash with optional + if workspace is dirty."""
    try:
        hash_result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        if hash_result.returncode != 0:
            return ""
        git_hash = hash_result.stdout.strip()
        # Check if workspace is dirty
        status_result = subprocess.run(
            ['git', 'status', '--porcelain'],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        if status_result.returncode == 0 and status_result.stdout.strip():
            git_hash += "+"
        return git_hash
    except Exception:
        return ""


def get_wikitext2(nsamples, seed, seqlen, tokenizer, bsz = 1):
    local_path = os.environ.get('DARTMOQ_WIKITEXT2_DIR')
    if local_path:
        from offline_experiment import resolve_wikitext2_files
        files = resolve_wikitext2_files(local_path)
        print(f"Loading local WikiText2 parquet: {local_path}", flush=True)
        local_data = load_dataset('parquet', data_files=files)
        traindata, testdata = local_data['train'], local_data['test']
    else:
        traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
        testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    if 'text' not in traindata.column_names or 'text' not in testdata.column_names:
        raise ValueError('WikiText2 train/test parquet must contain a text column')

    trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    import random
    random.seed(seed)
    trainloader = []


    for _ in range(0, nsamples, bsz):
        batch_i = None
        tar_i = None
        for _ in range(bsz):

            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            if batch_i is None:
                batch_i = inp
                tar_i = tar
            else:
                batch_i = torch.cat((batch_i, inp), 0)
                tar = torch.cat((tar_i, tar), 0)
        trainloader.append((batch_i, tar_i))
    return trainloader, testenc

def get_ptb(nsamples, seed, seqlen, tokenizer):

    traindata = load_dataset('ptb_text_only', 'penn_treebank', split='train')
    valdata = load_dataset('ptb_text_only', 'penn_treebank', split='validation')

    trainenc = tokenizer("\n\n".join(traindata['sentence']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(valdata['sentence']), return_tensors='pt')

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4(nsamples, seed, seqlen, tokenizer, bsz = 1):

    traindata = load_dataset(
        'allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train'
    )
    valdata = load_dataset(
        'allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation'
    )

    import random
    random.seed(seed)
    trainloader = []
        
    for _ in range(0, nsamples, bsz):
        batch_i = None
        tar_i = None
        for _ in range(bsz):
            
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] - seqlen - 1<= 0:
                    continue
                if trainenc.input_ids.shape[1] >= seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            if batch_i is None:
                batch_i = inp
                tar_i = tar
            else:
                batch_i = torch.cat((batch_i, inp), 0)
                tar = torch.cat((tar_i, tar), 0)

        trainloader.append((batch_i, tar_i))

    import random
    random.seed(0)
    valenc = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]['text'], return_tensors='pt')
            if tmp.input_ids.shape[1] - seqlen - 1<= 0:
                continue
            if tmp.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        valenc.append(tmp.input_ids[:, i:j])
    valenc = torch.hstack(valenc)
    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc)

    return trainloader, valenc 

def get_ptb_new(nsamples, seed, seqlen, tokenizer):

    traindata = load_dataset('ptb_text_only', 'penn_treebank', split='train')
    testdata = load_dataset('ptb_text_only', 'penn_treebank', split='test')

    trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt')
    testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4_new(nsamples, seed, seqlen, tokenizer):

    traindata = load_dataset(
        'allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train'
    )
    valdata = load_dataset(
        'allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation'
    )

    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        # print("c4 trainenc.input_ids.shape", trainenc.input_ids.shape, seqlen)
        i = random.randint(0, max(0, trainenc.input_ids.shape[1] - seqlen - 1))
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(nsamples * seqlen)]

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc)

    return trainloader, valenc


def get_loaders(name, nsamples=256, seed=0, seqlen=2048, tokenizer=None, bsz = 1):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, tokenizer, bsz = bsz)
    if 'ptb' in name:
        if 'new' in name:
            return get_ptb_new(nsamples, seed, seqlen, tokenizer)
        return get_ptb(nsamples, seed, seqlen, tokenizer)
    if 'c4' in name:
        if 'new' in name:
            return get_c4_new(nsamples, seed, seqlen, tokenizer)
        return get_c4(nsamples, seed, seqlen, tokenizer)
