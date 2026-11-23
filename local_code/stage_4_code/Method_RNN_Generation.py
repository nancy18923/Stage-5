"""
Concrete MethodModule class for the Stage 4 text generation RNN model
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.method import method
from local_code.stage_4_code.Dataset_Loader_Generation import tokenize, detokenize

import numpy as np
import torch
from torch import nn


class Method_RNN_Generation(method, nn.Module):
    data = None

    # ---- data spec ---------------------------------------------------
    # assigned by the script BEFORE run():  method_obj.vocab = train_obj.vocab
    vocab = None
    pad_index = 0
    unk_index = 1
    bos_index = 2
    eos_index = 3

    # ---- architecture ------------------------------------------------
    # no bidirectional here: a language model must not see the future tokens
    embedding_dim = 64
    hidden_dim = 128
    num_layers = 1
    cell_type = 'rnn'          # 'rnn' / 'lstm' / 'gru'
    dropout = 0.2

    # ---- weight tying / pretrained vectors ---------------------------
    # tying needs embedding_dim == hidden_dim and removes the whole LM head
    # (|V| x hidden parameters), which is the biggest regulariser at this corpus size
    tie_weights = False
    pretrained_path = None
    pretrained_dim = None
    glove_cache_dir = None
    freeze_embedding = False

    # context window used while sampling, keep it equal to the loader's max_len
    max_len = 24

    # ---- training ----------------------------------------------------
    max_epoch = 20
    learning_rate = 2e-3
    batch_size = 64
    weight_decay = 0.0
    grad_clip = 5.0
    optimizer_name = 'adam'
    device = 'cuda'
    early_stop_patience = None   # None = 不早停；建议 4
    scheduler_name = None        # None / 'cosine' / 'plateau'
    best_epoch = 0               # epoch with the lowest validation loss
    best_val_loss = float('inf')
    stop_epoch = 0               # epoch the loop actually ended on
    loss_history = None

    # ---- extras for the report ---------------------------------------
    # three word prompts used by 4-4, e.g. ['what did the', 'two artists had']
    sample_prompts = None
    model_path = None          # e.g. result/stage_4_result/rnn_joke.pt

    def __init__(self, mName, mDescription):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        self._built = False

    # ---- construction -------------------------------------------------
    def _build(self):
        if self._built:
            return
        if self.vocab is None:
            raise ValueError('the shared vocabulary is missing: set '
                             'method_obj.vocab = train_dataset.vocab before run()')

        self.embedding = nn.Embedding(len(self.vocab), self.embedding_dim,
                                      padding_idx=self.pad_index)
        self._load_pretrained()
        self.embedding.weight.requires_grad_(not self.freeze_embedding)
        self.embed_dropout = nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity()

        rnn_class = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}[self.cell_type]
        self.rnn = rnn_class(input_size=self.embedding_dim,
                             hidden_size=self.hidden_dim,
                             num_layers=self.num_layers,
                             batch_first=True,
                             dropout=self.dropout if self.num_layers > 1 else 0.0)

        # one logit per vocabulary word at every position, that is the whole LM head
        if self.tie_weights:
            if self.embedding_dim != self.hidden_dim:
                raise ValueError('weight tying needs embedding_dim == hidden_dim, got '
                                 f'{self.embedding_dim} and {self.hidden_dim}')
            # no bias: the tied matrix is the only parameter of the output layer
            self.decoder = nn.Linear(self.hidden_dim, len(self.vocab), bias=False)
            self.decoder.weight = self.embedding.weight
        else:
            self.decoder = nn.Linear(self.hidden_dim, len(self.vocab))
        self._built = True

    def _load_pretrained(self):
        """copy the GloVe rows into the embedding table (no-op without a path)

        run() calls reset() right after _build(), and reset() re-initialises every
        nn.Embedding, so this is called again there; otherwise the vectors would be
        silently replaced by random noise before the first epoch.
        """
        if not self.pretrained_path:
            return
        from local_code.stage_4_code.Pretrained_Embedding import load_pretrained_matrix
        matrix, hits = load_pretrained_matrix(self.pretrained_path, self.vocab.itos,
                                              dim=self.pretrained_dim,
                                              cache_dir=self.glove_cache_dir)
        if matrix.shape[1] != self.embedding_dim:
            raise ValueError(f'embedding_dim={self.embedding_dim} but the glove '
                             f'file provides {matrix.shape[1]}-d vectors')
        with torch.no_grad():
            init = self.embedding.weight.detach().clone()
            init[:matrix.shape[0]] = torch.from_numpy(matrix)
            self.embedding.weight.copy_(init)

    def forward(self, x):
        """(N, L) token ids -> (N, L, V) logits over the next token"""
        out, _ = self.rnn(self.embed_dropout(self.embedding(x)))
        return self.decoder(out)

    # ---- helpers ------------------------------------------------------
    def _set_mode(self, training):
        # do NOT call self.eval(): nn.Module.eval() is implemented as self.train(False),
        # and self.train is overridden below with the signature (x, y)
        nn.Module.train(self, training)

    def _compute_loss(self, logits, target):
        # ignore_index drops the positions past <eos> that the loader padded
        return nn.CrossEntropyLoss(ignore_index=self.pad_index)(
            logits.reshape(-1, logits.size(-1)), target.reshape(-1))

    def _make_optimizer(self):
        if self.optimizer_name == 'sgd':
            return torch.optim.SGD(self.parameters(), lr=self.learning_rate,
                                   momentum=0.9, weight_decay=self.weight_decay)
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate,
                                weight_decay=self.weight_decay)

    def _make_scheduler(self, optimizer):
        """'plateau' needs the val loss on every step, 'cosine' must be stepped bare"""
        if self.scheduler_name == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.max_epoch, eta_min=self.learning_rate * 0.05)
        if self.scheduler_name == 'plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=1)
        return None

    def _evaluate(self, X, Y):
        self._set_mode(False)
        with torch.no_grad():
            total_loss, correct, total = 0.0, 0, 0
            for i in range(0, len(X), 256):
                logits = self.forward(X[i:i + 256])
                total_loss += self._compute_loss(logits, Y[i:i + 256]).item() * len(logits)
                valid = Y[i:i + 256] != self.pad_index
                correct += ((logits.argmax(dim=-1) == Y[i:i + 256]) & valid).sum().item()
                total += valid.sum().item()
        self._set_mode(True)
        return total_loss / len(X), correct / max(total, 1)

    # ---- template interface -------------------------------------------
    def train(self, x, y):
        X = torch.as_tensor(x, dtype=torch.long, device=self.device)
        Y = torch.as_tensor(y, dtype=torch.long, device=self.device)
        optimizer = self._make_optimizer()
        scheduler = self._make_scheduler(optimizer)
        best_loss, best_epoch, best_state, bad = float('inf'), 0, None, 0

        test_X = test_Y = None
        if self.data is not None and 'test' in self.data:
            test_X = torch.as_tensor(self.data['test']['X'], dtype=torch.long, device=self.device)
            test_Y = torch.as_tensor(self.data['test']['Y'], dtype=torch.long, device=self.device)

        self._set_mode(True)
        for epoch in range(self.max_epoch):
            perm = torch.randperm(len(X), device=self.device)
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_total = 0

            for i in range(0, len(X), self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb, yb = X[idx], Y[idx]

                logits = self.forward(xb)
                loss = self._compute_loss(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
                optimizer.step()

                valid = yb != self.pad_index
                bs = len(idx)
                epoch_loss += loss.item() * bs
                epoch_correct += ((logits.argmax(dim=-1) == yb) & valid).sum().item()
                epoch_total += valid.sum().item()

            train_loss = epoch_loss / len(X)
            train_acc = epoch_correct / max(epoch_total, 1)
            self.loss_history['train_loss'].append(train_loss)
            self.loss_history['train_acc'].append(train_acc)
            self.loss_history['lr'].append(optimizer.param_groups[0]['lr'])

            message = (f'epoch {epoch + 1:02d}/{self.max_epoch} | '
                       f'loss {train_loss:.4f} (ppl {np.exp(train_loss):.2f}) | '
                       f'token acc {train_acc:.4f}')

            early_stop = False
            if test_X is not None:
                test_loss, test_acc = self._evaluate(test_X, test_Y)
                self.loss_history['test_loss'].append(test_loss)
                self.loss_history['test_acc'].append(test_acc)
                self.loss_history['test_ppl'].append(float(np.exp(test_loss)))
                message += (f' | val loss {test_loss:.4f} '
                            f'(ppl {np.exp(test_loss):.2f}) | val acc {test_acc:.4f}')
                if test_loss < best_loss - 1e-3:
                    best_loss, best_epoch, bad = test_loss, epoch + 1, 0
                    # .clone() is mandatory: optimizer.step() overwrites these tensors
                    # in place, a bare state_dict() would keep pointing at the live ones
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                else:
                    bad += 1
                if scheduler is not None:
                    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(test_loss)
                    else:
                        scheduler.step()
                early_stop = bool(self.early_stop_patience) and bad >= self.early_stop_patience
                if early_stop:
                    self.stop_epoch = epoch + 1

            print(message)
            if early_stop:
                print(f'--early stop at epoch {epoch + 1}: no val improvement for {bad} epochs')
                break

        # the last epoch is the most overfitted one, so hand the best one back
        if best_state is not None and best_epoch != len(self.loss_history['train_loss']):
            self.load_state_dict(best_state)
            print(f'--restored best weights from epoch {best_epoch} (val loss {best_loss:.4f})')
        self.best_epoch, self.best_val_loss = best_epoch, best_loss

    def test(self, x):
        """next token prediction for every position, (N, L), greedy"""
        self._set_mode(False)
        predictions = []
        with torch.no_grad():
            for i in range(0, len(x), 256):
                xb = torch.as_tensor(x[i:i + 256], dtype=torch.long, device=self.device)
                predictions.append(self.forward(xb).argmax(dim=-1).cpu().numpy())
        return np.concatenate(predictions)

    # ---- sampling ------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=30, temperature=0.8, top_k=None,
                 greedy=False, seed=None):
        """continue `prompt` (a string of >= 3 words) until <eos> or max_new_tokens"""
        self._build()
        self._set_mode(False)

        ids = list(self.vocab.encode(tokenize(prompt)))
        if not ids:
            raise ValueError(f'the prompt {prompt!r} contains no known word')

        generator = None
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)

        for _ in range(max_new_tokens):
            # the model was trained on right padded windows, so the pads go at the
            # end again and the logits of interest sit at index (real length - 1),
            # not at the last position of the tensor
            context = ids[-self.max_len:]
            real = len(context)
            if real < self.max_len:
                context = context + [self.pad_index] * (self.max_len - real)

            x = torch.as_tensor([context], dtype=torch.long, device=self.device)
            logits = self.forward(x)[0, real - 1].clone()

            # these three can never be a sensible continuation
            for blocked in (self.pad_index, self.unk_index, self.bos_index):
                logits[blocked] = -float('inf')

            # no-repeat-3gram guard: many jokes end in "...", so without this greedy
            # decoding happily emits "a bar................" until it hits the limit
            if len(ids) >= 2 and ids[-1] == ids[-2]:
                logits[ids[-1]] = -float('inf')

            if greedy:
                next_id = int(logits.argmax())
            else:
                logits = logits / max(temperature, 1e-6)
                if top_k:
                    k = min(top_k, int((logits > -float('inf')).sum()))
                    threshold = torch.topk(logits, k).values[-1]
                    logits[logits < threshold] = -float('inf')
                probabilities = torch.softmax(logits, dim=-1).cpu()
                next_id = int(torch.multinomial(probabilities, 1, generator=generator))

            if next_id == self.eos_index:
                break
            ids.append(next_id)

        return detokenize(self.vocab.decode(ids))

    # ---- template interface -------------------------------------------
    def run(self):
        self._build()
        self.to(self.device)
        self.reset()  # every run starts from freshly initialised weights
        self._load_pretrained()  # ... except the embedding, which reset() just wiped
        self.loss_history = {'train_loss': [], 'train_acc': [],
                             'test_loss': [], 'test_acc': [], 'test_ppl': [], 'lr': []}

        params = sum(p.numel() for p in self.parameters())
        print(f'{self.method_name}: cell={self.cell_type}, emb={self.embedding_dim}, '
              f'hidden={self.hidden_dim}, layers={self.num_layers}, '
              f'dropout={self.dropout} | vocab={len(self.vocab)} | params={params:,}')
        print('--start training...')
        self.train(self.data['train']['X'], self.data['train']['Y'])

        print('--start testing...')
        pred_Y = self.test(self.data['test']['X'])
        true_Y = self.data['test']['Y']

        # an 4459 class "precision" is meaningless, so only the positions that
        # actually carry a target are handed to the evaluator: what is left is
        # a plain next token accuracy
        valid = true_Y != self.pad_index
        result = {'pred_Y': pred_Y[valid], 'true_Y': true_Y[valid],
                  'loss_history': self.loss_history}

        if self.sample_prompts:
            print('--start generating...')
            result['samples'] = []
            for prompt in self.sample_prompts:
                text = self.generate(prompt, seed=2)
                result['samples'].append({'prompt': prompt, 'generated': text})
                print(f'  [{prompt}] -> {text}')

        if self.model_path:
            torch.save(self.state_dict(), self.model_path)
            print(f'--weights saved to {self.model_path}')

        return result

    def reset(self):
        for m in self.modules():
            # nn.Embedding / nn.RNN / nn.LSTM / nn.GRU also expose reset_parameters();
            # forgetting them here would keep the weights of the previous run
            if isinstance(m, (nn.Linear, nn.Embedding, nn.RNN, nn.LSTM, nn.GRU)):
                m.reset_parameters()
