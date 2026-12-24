import os
os.environ["PYTHONHASHSEED"] = "1234"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import json
import time
import math
import random
import hashlib
import torch
import torch.nn as nn
import numpy as np
from contextlib import closing
from ArithmeticCoder import (
    ArithmeticEncoder,
    ArithmeticDecoder,
    BitOutputStream,
    BitInputStream
)

DEFAULT_PARAMS = {
    "seq_length": 8,
    "num_layers": 1,
    "rnn_units": 256,
    "gru_units": 128,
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
gru_units = int(params["gru_units"])
batch_size = int(params["batch_size"])
embedding_size = int(params["embedding_size"])
start_learning_rate = float(params["start_learning_rate"])
end_learning_rate = float(params["end_learning_rate"])

aux_weight = 0.25
cache_theta = 16.0
cache_lr_scale = 20.0
exact_orders = [1, 2, 3, 4, 6, 8]
long_orders = [12, 16, 24, 32]
history_len = max(long_orders)

mode = "both"
FREQ_SCALE = 16000000
SEED = 1234

path_to_file = "data/enwik5"
path_to_compressed = path_to_file + "_compressed.dat"
path_to_decompressed = path_to_file + "_decompressed.dat"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

vocab_bytes = []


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


def caps_encode(raw):
    if not any(65 <= b <= 90 for b in raw):
        return raw, 0
    used = set(raw)
    flag = next((b for b in range(1, 256) if b not in used), 0)
    if flag == 0:
        return raw, 0
    out = bytearray()
    for b in raw:
        if 65 <= b <= 90:
            out.append(flag)
            out.append(b + 32)
        else:
            out.append(b)
    return bytes(out), flag


def caps_decode(data, flag):
    if flag == 0:
        return bytes(data)
    out = bytearray()
    upper = False
    for b in data:
        if upper:
            out.append(b - 32)
            upper = False
        elif b == flag:
            upper = True
        else:
            out.append(b)
    return bytes(out)


class OutputHead(nn.Module):
    def __init__(self, in_size, vocab_size):
        super().__init__()
        self.output = nn.Linear(in_size, vocab_size)
        self.log_tau = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        log_tau = torch.clamp(self.log_tau, min=math.log(0.9), max=math.log(1.1))
        return self.output(x) / torch.exp(log_tau)


class RecurrentNet(nn.Module):
    def __init__(self, vocab_size, cell, units):
        super().__init__()
        self.cell = cell
        self.units = units
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        rnn_class = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_class(input_size=embedding_size, hidden_size=units,
                             num_layers=num_layers, batch_first=True, dropout=0.0)
        self.head = OutputHead(units, vocab_size)

    def forward(self, x, hidden):
        emb = self.embedding(x)
        _, next_hidden = self.rnn(emb[:, :1, :], hidden)
        out, _ = self.rnn(emb[:, 1:, :], next_hidden)
        self.last = out[:, -1, :]
        return self.head(self.last), next_hidden

    def init_hidden(self, n):
        h = torch.zeros(num_layers, n, self.units, device=device)
        if self.cell == "lstm":
            return h, torch.zeros(num_layers, n, self.units, device=device)
        return h


class Ensemble(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.lstm = RecurrentNet(vocab_size, "lstm", rnn_units)
        self.gru = RecurrentNet(vocab_size, "gru", gru_units)
        self.mix_w = nn.Parameter(torch.zeros(2))
        self.mix_c = nn.Parameter(torch.zeros(2))

    def forward(self, x, hidden):
        l1, h1 = self.lstm(x, hidden[0])
        l2, h2 = self.gru(x, hidden[1])
        lp1 = torch.log_softmax(l1, dim=1)
        lp2 = torch.log_softmax(l2, dim=1)
        self.member_logp = (lp1, lp2)
        conf = torch.stack([lp1.max(dim=1).values, lp2.max(dim=1).values], dim=1).exp()
        g = torch.log_softmax(self.mix_w + self.mix_c * conf, dim=1)
        mixed = torch.logsumexp(torch.stack([g[:, :1] + lp1, g[:, 1:] + lp2]), dim=0)
        self.last = self.lstm.last
        return mixed, (h1, h2)

    def init_hidden(self, n):
        return (self.lstm.init_hidden(n), self.gru.init_hidden(n))


class NeuralCache(nn.Module):
    def __init__(self, vocab_size, capacity, dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.keys = torch.zeros(capacity, dim, device=device)
        self.values = torch.zeros(capacity, dtype=torch.long, device=device)
        self.n = 0
        self.step = 0
        self.ages = torch.zeros(capacity, device=device)
        self.recency = nn.Parameter(torch.tensor(0.0))
        n_ctx = len(exact_orders) + 2 + len(long_orders)
        self.history = None
        self.ctx = torch.zeros(capacity, n_ctx, dtype=torch.long, device=device)
        self.match_bonus = nn.Parameter(torch.zeros(n_ctx))
        self.word = None
        self.prev_word = None
        self.is_letter = None
        self.q_ctx = None
        self.log_theta = nn.Parameter(torch.tensor([math.log(cache_theta)]))
        self.gate_a = nn.Parameter(torch.full((1,), -3.0))
        self.gate_b = nn.Parameter(torch.full((1,), 2.0))
        self.gate_c = nn.Parameter(torch.zeros(1))
        self.gate_d = nn.Parameter(torch.zeros(1))

    def contexts(self, window):
        codes = []
        for k in exact_orders:
            c = torch.zeros(window.shape[0], dtype=torch.long, device=device)
            for i in range(k):
                c = c * self.vocab_size + window[:, -1 - i]
            codes.append(c)
        if self.word is None:
            self.word = torch.zeros(window.shape[0], dtype=torch.long, device=device)
            self.prev_word = torch.zeros_like(self.word)
        codes.append(self.word)
        codes.append((self.prev_word * 1000033 + self.word) % 2305843009213693951)
        h = torch.zeros(window.shape[0], dtype=torch.long, device=device)
        for i in range(1, history_len + 1):
            h = (h * 1000003 + self.history[:, -i] + 1) % 2147483647
            if i in long_orders:
                codes.append(h)
        return torch.stack(codes, dim=1)

    def mix(self, probs, query, window):
        self.q_ctx = self.contexts(window)
        if self.n == 0:
            return probs
        q = nn.functional.normalize(query, dim=1)
        sim = q @ self.keys[:self.n].t()
        index = self.values[:self.n].view(1, -1).expand(q.shape[0], -1)
        best = sim.max(dim=1).values.view(-1, 1)

        age = (self.step - self.ages[:self.n]) / 1000.0
        extra = 0.0
        extra = extra + self.recency * age.view(1, -1)

        keys_ctx = self.ctx[:self.n]
        same = self.q_ctx[:, :1] == keys_ctx[:, 0].view(1, -1)
        bonus = self.match_bonus[0] * same.float()
        rows, cols = same.nonzero(as_tuple=True)
        more = (self.q_ctx[rows, 1:] == keys_ctx[cols, 1:]).float()
        bonus = bonus.index_put((rows, cols), more @ self.match_bonus[1:], accumulate=True)
        extra = extra + bonus

        w = torch.softmax(torch.exp(self.log_theta[0]) * sim + extra, dim=1)
        p_cache = torch.zeros_like(probs).scatter_add(1, index, w)

        score = self.gate_a + self.gate_b * best
        score = score + self.gate_c * probs.max(dim=1).values.view(-1, 1)
        score = score + self.gate_d * p_cache.max(dim=1).values.view(-1, 1)
        gate = torch.softmax(torch.cat([torch.zeros_like(best), score], dim=1), dim=1)
        return gate[:, :1] * probs + gate[:, 1:2] * p_cache

    def add(self, query, symbols, mask):
        keep = mask > 0
        k = int(keep.sum().item())
        if k == 0:
            return
        with torch.no_grad():
            q = nn.functional.normalize(query, dim=1)
        self.keys[self.n:self.n + k] = q[keep]
        self.values[self.n:self.n + k] = symbols[keep]
        self.ages[self.n:self.n + k] = float(self.step)
        self.ctx[self.n:self.n + k] = self.q_ctx[keep]
        self.history = torch.cat([self.history[:, 1:], symbols.view(-1, 1)], dim=1)

        letter = self.is_letter[symbols]
        grown = (self.word * 1000003 + symbols + 1) % 2147483647
        ended = (~letter) & (self.word != 0)
        self.prev_word = torch.where(ended, self.word, self.prev_word)
        self.word = torch.where(letter, grown, torch.zeros_like(grown))

        self.n += k
        self.step += 1


def detach_hidden(hidden):
    if isinstance(hidden, tuple):
        return tuple(detach_hidden(t) for t in hidden)
    return hidden.detach()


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


def train_step(pos, seq_input, length, coder, model, optimizer, compress, data, hidden):
    split = math.ceil(length / batch_size)

    model.train()

    optimizer.zero_grad(set_to_none=True)
    set_learning_rate(optimizer, pos, split)

    logits, new_hidden = model(seq_input, hidden)
    probs = torch.softmax(logits, dim=1)
    probs = model.cache.mix(probs, model.last, seq_input)
    probs_np = probs.detach().cpu().numpy()

    symbols = []
    mask = []

    for i in range(batch_size):
        index = pos + 1 + i * split
        freq = make_freqs_from_probs_1d(probs_np[i])
        symbol = get_symbol(index, length, freq, coder, compress, data)

        symbols.append(symbol)
        mask.append(1.0 if index < length else 0.0)

    symbols_tensor = torch.tensor(symbols, dtype=torch.long, device=device)
    mask_tensor = torch.tensor(mask, dtype=torch.float32, device=device)

    query = model.last
    selected_probs = probs.gather(1, symbols_tensor.view(-1, 1)).view(-1)
    selected_probs = torch.clamp(selected_probs, min=1e-7, max=1.0)

    loss = torch.sum(-torch.log(selected_probs) * mask_tensor)
    for lp in model.member_logp:
        loss = loss + aux_weight * torch.sum(
            -lp.gather(1, symbols_tensor.view(-1, 1)).view(-1) * mask_tensor)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
    optimizer.step()
    model.cache.add(query, symbols_tensor, mask_tensor)

    next_col = symbols_tensor.view(batch_size, 1)
    seq_input = torch.cat([seq_input[:, 1:], next_col], dim=1).detach()
    hidden = detach_hidden(new_hidden)

    return seq_input, hidden


def process(compress, length, vocab_size, coder, data):
    reset_seed()

    model = Ensemble(vocab_size).to(device)
    model.cache = NeuralCache(vocab_size, length, rnn_units)
    model.cache.is_letter = torch.tensor([chr(b).isalpha() for b in vocab_bytes],
                                         dtype=torch.bool, device=device)

    fast_params = list(model.cache.parameters()) + [model.mix_w, model.mix_c]
    gru_params = list(model.gru.parameters())
    separate = {id(p) for p in fast_params + gru_params}
    optimizer = torch.optim.Adam(
        [
            {"params": [p for p in model.parameters() if id(p) not in separate]},
            {"params": fast_params, "lr_scale": cache_lr_scale},
            {"params": gru_params, "lr_scale": 1.0},
        ],
        lr=start_learning_rate,
        betas=(0.0, 0.9999),
        eps=1e-5
    )

    split = math.ceil(length / batch_size)

    uniform_freq = make_uniform_freqs(vocab_size)

    symbols = []

    for i in range(batch_size):
        index = i * split
        symbol = get_symbol(index, length, uniform_freq, coder, compress, data)
        symbols.append(symbol)

    seq_input = torch.tensor(symbols, dtype=torch.long, device=device).view(batch_size, 1)
    model.cache.history = seq_input.repeat(1, history_len)
    seq_input = seq_input.repeat(1, seq_length)

    hidden = model.init_hidden(batch_size)

    pos = 0
    while pos < split:
        seq_input, hidden = train_step(
            pos=pos,
            seq_input=seq_input,
            length=length,
            coder=coder,
            model=model,
            optimizer=optimizer,
            compress=compress,
            data=data,
            hidden=hidden
        )
        pos += 1

    if compress:
        coder.finish()


def compression():
    raw = open(path_to_file, "rb").read()
    raw, flag = caps_encode(raw)
    vocab = sorted(set(raw))

    vocab_size = max(1, len(vocab))
    vocab_bytes[:] = list(vocab)

    char2idx = {b: i for i, b in enumerate(vocab)}
    int_list = [char2idx[b] for b in raw]

    length = len(int_list)

    with open(path_to_compressed, "wb") as out:
        out.write(length.to_bytes(5, byteorder="big", signed=False))
        out.write(bytes((flag,)))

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
        flag = inp.read(1)[0]

        with open(path_to_decompressed, "wb") as out:
            with closing(BitInputStream(inp)) as bitin:
                vocab = []

                for i in range(256):
                    bit = bitin.read()

                    if bit == 1:
                        vocab.append(i)

                vocab_size = max(1, len(vocab))
                vocab_bytes[:] = list(vocab)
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
                decoded = bytes(int(idx2char[output[i]]) for i in range(length))
                out.write(caps_decode(decoded, flag))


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
    main()
