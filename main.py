import os
os.environ["PYTHONHASHSEED"] = "1234"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import json
import time
import math
import random
import contextlib
import hashlib
import torch
import torch.nn as nn
import numpy as np
from contextlib import closing
import traceback
from ArithmeticCoder import (
    ArithmeticEncoder,
    ArithmeticDecoder,
    BitOutputStream,
    BitInputStream
)
DEFAULT_PARAMS = {
    "seq_length": 13,
    "num_layers": 1,
    "rnn_units": 768,
    "embedding_size": 150,
    "start_learning_rate": 0.005,
    "end_learning_rate": 0.0001,
    "batch_size": 128
}
params = DEFAULT_PARAMS.copy()
if os.path.exists("params.json"):
    with open("params.json", "r", encoding="utf-8") as f:
        params.update(json.load(f))

seq_length = int(params["seq_length"])
num_layers = int(params["num_layers"])
rnn_units = int(params["rnn_units"])
batch_size = int(params["batch_size"])
embedding_size = int(params["embedding_size"])
start_learning_rate = float(params["start_learning_rate"])
end_learning_rate = float(params["end_learning_rate"])

mode = os.environ.get("MODE", "both")

# ---- Context-mixing settings (the improvement) ----
CM_ORDERS = [int(x) for x in os.environ.get("CM_ORDERS", "1,2,3,4,5,6,8").split(",")]
CM_ALPHA = float(os.environ.get("CM_ALPHA", "0.05"))     # additive smoothing for counts
MIX_LR_SCALE = float(os.environ.get("MIX_LR_SCALE", "1.0"))
MIX_INIT = float(os.environ.get("MIX_INIT", "0.2"))
NUM_BUCKETS = 8   # confidence buckets by how many times a context was seen
FREQ_SCALE = 16000000
SEED = 1234

path_to_file = "data/enwik5"
path_to_compressed = path_to_file + "_compressed.dat"
path_to_decompressed = path_to_file + "_decompressed.dat"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

def reset_gpu_memory_stats():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def get_peak_gpu_memory_gb():
    if not torch.cuda.is_available():
        return None
    try:
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        return max(allocated, reserved) / (1024.0 ** 3)
    except Exception:
        return None

class NeuralByteModel(nn.Module):
    def __init__(self, vocab_size, embedding_size, rnn_units, num_layers):
        super().__init__()

        self.vocab_size = int(vocab_size)
        self.embedding_size = int(embedding_size)
        self.rnn_units = int(rnn_units)
        self.num_layers = int(num_layers)

        self.embedding = nn.Embedding(self.vocab_size, self.embedding_size)

        self.rnn = nn.LSTM(
            input_size=self.embedding_size,
            hidden_size=self.rnn_units,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=0.0
        )

        self.output = nn.Linear(self.rnn_units, self.vocab_size)
        self.log_tau = nn.Parameter(torch.zeros(()))

    def forward(self, x, hidden):
        emb = self.embedding(x)
        out, new_hidden = self.rnn(emb, hidden)
        last = out[:, -1, :]

        logits = self.output(last)

        log_tau = torch.clamp(
            self.log_tau,
            min=math.log(0.9),
            max=math.log(1.1)
        )

        tau = torch.exp(log_tau)
        logits = logits / tau

        return logits, new_hidden

    def init_hidden(self, batch_size_value):
        h = torch.zeros(
            self.num_layers,
            batch_size_value,
            self.rnn_units,
            device=device
        )

        c = torch.zeros(
            self.num_layers,
            batch_size_value,
            self.rnn_units,
            device=device
        )

        return h, c


class ContextModel:
    """Order-k frequency models (k in CM_ORDERS), shared by all batch streams.

    For every stream we look at the last k symbols *of the same segment*
    (these are always already known to the decoder) and keep a count of
    which symbol followed that context so far. The counts are updated only
    after a symbol is coded, so encoder and decoder stay in sync.
    """

    def __init__(self, vocab_size, length, split):
        self.V = int(vocab_size)
        self.length = length
        self.split = split
        self.orders = CM_ORDERS
        self.K = len(self.orders)
        self.maps = [dict() for _ in self.orders]
        self.cap = 1 << 14
        self.counts = np.zeros((self.cap, self.V), dtype=np.float32)
        self.totals = np.zeros((self.cap,), dtype=np.float32)
        self.n_rows = 1  # row 0 = "context not available", always empty
        self.ids = None
        self.log_uniform = -math.log(self.V)

    def _new_row(self):
        if self.n_rows >= self.cap:
            self.cap *= 2
            c = np.zeros((self.cap, self.V), dtype=np.float32)
            c[:self.n_rows] = self.counts[:self.n_rows]
            t = np.zeros((self.cap,), dtype=np.float32)
            t[:self.n_rows] = self.totals[:self.n_rows]
            self.counts, self.totals = c, t
        r = self.n_rows
        self.n_rows += 1
        return r

    def predict(self, pos, data):
        """Returns log-probs (B,K,V) and confidence buckets (B,K) for step `pos`."""
        B = batch_size
        ids = np.zeros((B, self.K), dtype=np.int64)
        for i in range(B):
            start = i * self.split
            index = pos + 1 + start          # symbol being predicted
            if index >= self.length:
                continue
            avail = index - start            # known symbols in this segment
            for j, k in enumerate(self.orders):
                if k > avail:
                    continue
                key = tuple(data[index - k:index])
                m = self.maps[j]
                r = m.get(key)
                if r is None:
                    r = self._new_row()
                    m[key] = r
                ids[i, j] = r
        self.ids = ids
        c = self.counts[ids]                 # (B,K,V)
        n = self.totals[ids]                 # (B,K)
        logp = np.log((c + CM_ALPHA) / (n[..., None] + CM_ALPHA * self.V))
        # bucket: 0 means never seen; then roughly log2 of the count
        buckets = np.minimum(np.floor(np.log2(n + 1.0)).astype(np.int64), NUM_BUCKETS - 1)
        return logp.astype(np.float32), buckets

    def update(self, symbols, mask):
        ids = self.ids
        for i in range(len(symbols)):
            if not mask[i]:
                continue
            s = symbols[i]
            for j in range(self.K):
                r = ids[i, j]
                if r == 0:
                    continue
                self.counts[r, s] += 1.0
                self.totals[r] += 1.0


class Mixer(nn.Module):
    """Learns online how much to trust the LSTM vs. each context order.

    p(x) ~ exp( w_lstm * log p_lstm(x) + sum_k w_k[conf_k] * log p_k(x) )
    The weight of order k depends on how often its context was seen.
    """

    def __init__(self, K):
        super().__init__()
        self.w_lstm = nn.Parameter(torch.ones(()))
        self.w_cm = nn.Parameter(torch.full((K, NUM_BUCKETS), MIX_INIT))
        with torch.no_grad():
            self.w_cm[:, 0] = 0.0  # unseen context carries no information

    def forward(self, lstm_logits, cm_logp, buckets):
        lstm_logp = torch.log_softmax(lstm_logits, dim=1)
        K = cm_logp.shape[1]
        w = self.w_cm[torch.arange(K, device=cm_logp.device).view(1, K), buckets]  # (B,K)
        mixed = self.w_lstm * lstm_logp + torch.sum(w.unsqueeze(-1) * cm_logp, dim=1)
        return mixed


def detach_hidden(hidden):
    h, c = hidden
    return h.detach(), c.detach()


def set_learning_rate(optimizer, step, total_steps):
    total_steps = max(1, int(total_steps))
    step = min(max(0, int(step)), total_steps)

    progress = float(step) / float(total_steps)
    lr = end_learning_rate + (start_learning_rate - end_learning_rate) * (1.0 - progress)

    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)

    return lr

def make_freqs_from_probs_1d(probs_1d):
    counts = (probs_1d * float(FREQ_SCALE) + 1.0).astype(np.int64)
    counts[counts < 1] = 1

    freqs = np.cumsum(counts, dtype=np.int64)

    if freqs[-1] <= 0:
        freqs = np.arange(1, len(probs_1d) + 1, dtype=np.int64)

    return freqs

def make_uniform_freqs(vocab_size):
    probs = np.full((int(vocab_size),), 1.0 / float(vocab_size), dtype=np.float64)
    return make_freqs_from_probs_1d(probs)

def get_symbol(index, length, freq, coder, compress, data):
    symbol = 0

    if index < length:
        if compress:
            symbol = int(data[index])
            coder.write(freq, symbol)
        else:
            symbol = int(coder.read(freq))
            data[index] = symbol

    return symbol

def train_step(pos, seq_input, length, vocab_size, coder, model, optimizer, compress, data, hidden, cm, mixer):
    split = math.ceil(length / batch_size)

    model.train()

    optimizer.zero_grad(set_to_none=True)
    set_learning_rate(optimizer, pos, split)

    logits, new_hidden = model(seq_input, hidden)
    cm_logp_np, buckets_np = cm.predict(pos, data)
    cm_logp = torch.from_numpy(cm_logp_np).to(device)
    buckets = torch.from_numpy(buckets_np).to(device)
    mixed = mixer(logits, cm_logp, buckets)
    probs = torch.softmax(mixed, dim=1)
    probs_np = probs.detach().cpu().numpy()

    symbols = []
    mask = []

    for i in range(batch_size):
        index = pos + 1 + i * split
        freq = make_freqs_from_probs_1d(probs_np[i])
        symbol = get_symbol(index, length, freq, coder, compress, data)

        symbols.append(symbol)

        if index < length:
            mask.append(1.0)
        else:
            mask.append(0.0)

    symbols_tensor = torch.tensor(symbols, dtype=torch.long, device=device)
    mask_tensor = torch.tensor(mask, dtype=torch.float32, device=device)

    selected_probs = probs.gather(1, symbols_tensor.view(-1, 1)).view(-1)
    selected_probs = torch.clamp(selected_probs, min=1e-7, max=1.0)

    loss = torch.sum(-torch.log(selected_probs) * mask_tensor)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
    torch.nn.utils.clip_grad_norm_(mixer.parameters(), max_norm=3.0)
    optimizer.step()

    cm.update(symbols, mask)

    next_col = symbols_tensor.view(batch_size, 1)
    seq_input = torch.cat([seq_input[:, 1:], next_col], dim=1).detach()
    hidden = detach_hidden(new_hidden)

    denom = int(mask_tensor.sum().item())

    if denom > 0:
        cross_entropy = float(torch.sum(torch.log2(selected_probs.detach()) * mask_tensor).item())
    else:
        cross_entropy = 0.0

    return seq_input, hidden, cross_entropy, denom

def process(compress, length, vocab_size, coder, data):
    reset_seed()

    model = NeuralByteModel(
        vocab_size=vocab_size,
        embedding_size=embedding_size,
        rnn_units=rnn_units,
        num_layers=num_layers
    ).to(device)

    split = math.ceil(length / batch_size)

    cm = ContextModel(vocab_size, length, split)
    mixer = Mixer(cm.K).to(device)

    optimizer = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr_scale": 1.0},
            {"params": mixer.parameters(), "lr_scale": MIX_LR_SCALE},
        ],
        lr=start_learning_rate,
        betas=(0.0, 0.9999),
        eps=1e-5
    )

    uniform_freq = make_uniform_freqs(vocab_size)

    symbols = []

    for i in range(batch_size):
        index = i * split
        symbol = get_symbol(index, length, uniform_freq, coder, compress, data)
        symbols.append(symbol)

    seq_input = torch.tensor(symbols, dtype=torch.long, device=device).view(batch_size, 1)
    seq_input = seq_input.repeat(1, seq_length)

    hidden = model.init_hidden(batch_size)

    pos = 0
    cross_entropy = 0.0
    denom = 0

    while pos < split:
        seq_input, hidden, ce, d = train_step(
            pos=pos,
            seq_input=seq_input,
            length=length,
            vocab_size=vocab_size,
            coder=coder,
            model=model,
            optimizer=optimizer,
            compress=compress,
            data=data,
            hidden=hidden,
            cm=cm,
            mixer=mixer
        )

        cross_entropy += ce
        denom += d
        pos += 1

    if compress:
        coder.finish()

def compression():
    raw = open(path_to_file, "rb").read()
    vocab = sorted(set(raw))

    vocab_size = max(1, len(vocab))

    char2idx = {b: i for i, b in enumerate(vocab)}
    int_list = [char2idx[b] for b in raw]

    length = len(int_list)

    with open(path_to_compressed, "wb") as out:
        out.write(length.to_bytes(5, byteorder="big", signed=False))

        with closing(BitOutputStream(out)) as bitout:
            vocab_set = set(vocab)

            for i in range(256):
                bitout.write(1 if i in vocab_set else 0)

            encoder = ArithmeticEncoder(32, bitout)

            process(
                compress=True,
                length=length,
                vocab_size=vocab_size,
                coder=encoder,
                data=int_list
            )

def decompression():
    with open(path_to_compressed, "rb") as inp:
        length = int.from_bytes(inp.read(5), byteorder="big", signed=False)

        with open(path_to_decompressed, "wb") as out:
            with closing(BitInputStream(inp)) as bitin:
                vocab = []

                for i in range(256):
                    bit = bitin.read()

                    if bit == 1:
                        vocab.append(i)

                vocab_size = max(1, len(vocab))
                output = [0] * length

                decoder = ArithmeticDecoder(32, bitin)

                process(
                    compress=False,
                    length=length,
                    vocab_size=vocab_size,
                    coder=decoder,
                    data=output
                )

                idx2char = np.array(vocab, dtype=np.uint8)

                for i in range(length):
                    out.write(bytes((int(idx2char[output[i]]),)))


def md5_file(path):
    h = hashlib.md5()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

def write_result(success, compression_ratio=None, time_spent=None, error=None, peak_gpu_memory_gb=None):
    result = {
        "success": bool(success),
        "compression_ratio": compression_ratio,
        "time_spent": round(float(time_spent), 2) if time_spent is not None else None,
        "peak_gpu_memory_gb": round(float(peak_gpu_memory_gb), 4) if peak_gpu_memory_gb is not None else None
    }

    if error is not None:
        result["error"] = str(error)

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)


def main():
    start = time.time()

    try:
        reset_seed()
        reset_gpu_memory_stats()

        if mode == "compress" or mode == "both":
            print('Encoding started')
            compression()
            if mode == "compress":
                print("Compressed size:", os.path.getsize(path_to_compressed),
                      "Time:", round(time.time() - start, 2))
                return

        if mode == "decompress" or mode == "both":
            print('Decoding started')
            decompression()

        hash_dec = md5_file(path_to_decompressed)
        hash_orig = md5_file(path_to_file)

        if hash_dec != hash_orig:
            raise RuntimeError("MD5 mismatch after decompression")

        original_size = os.path.getsize(path_to_file)
        compressed_size = os.path.getsize(path_to_compressed)

        if compressed_size <= 0:
            raise RuntimeError("Compressed file is empty")

        compression_ratio = original_size / compressed_size
        elapsed = time.time() - start
        peak_gpu_memory_gb = get_peak_gpu_memory_gb()

        if peak_gpu_memory_gb is None:
            gpu_mem_text = "N/A (CPU)"
        else:
            gpu_mem_text = f"{peak_gpu_memory_gb:.2f} GB"

        print(f'Compression ratio: {compression_ratio:.2f}, Time: {elapsed:.2f}, GPU memory: {gpu_mem_text}')
      
        write_result(
            success=True,
            compression_ratio=round(float(compression_ratio), 4),
            time_spent=elapsed,
            peak_gpu_memory_gb=peak_gpu_memory_gb
        )

    except Exception as e:
        elapsed = time.time() - start

        write_result(
            success=False,
            compression_ratio=None,
            time_spent=elapsed,
            error=str(e),
            peak_gpu_memory_gb=get_peak_gpu_memory_gb()
        )

        raise

if __name__ == "__main__":
    #import faulthandler
    #faulthandler.enable(open("faulthandler.log", "w"))

    #try:
    main()
    #except Exception:
    #    traceback.print_exc()
    #    raise