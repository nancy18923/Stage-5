"""
Concrete MethodModule class for the Stage 4 text classification RNN model
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.method import method

import numpy as np
import torch
from torch import nn


class Method_RNN_Classification(method, nn.Module):
    data = None

    # ---- data spec ---------------------------------------------------
    # assigned by the script BEFORE run():  method_obj.vocab = train_obj.vocab
    # the network cannot be built without it, so _build() is deferred to run()
    vocab = None
    num_classes = 2
    pad_index = 0

    # ---- architecture: every knob below is for the ablation study -----
    embedding_dim = 64
    hidden_dim = 64
    num_layers = 1
    cell_type = 'rnn'          # 'rnn' / 'lstm' / 'gru'
    bidirectional = False
    pooling = 'mean'           # 'mean' / 'last' / 'max'
    dropout = 0.3              # embedding + classifier dropout
    freeze_embedding = False   # True keeps the word vectors fixed (pretrained or random)

    # ---- pretrained word vectors -------------------------------------
    # when pretrained_path is set the embedding table is initialised from that
    # GloVe file and embedding_dim has to match its dimensionality
    pretrained_path = None
    pretrained_dim = None
    glove_cache_dir = None

    # ---- training ----------------------------------------------------
    max_epoch = 10
    learning_rate = 1e-3
    batch_size = 128
    weight_decay = 0.0
    grad_clip = 5.0            # RNN/LSTM blow up easily, keep this on
    loss_func = 'ce'           # 'ce' / 'nll'
    optimizer_name = 'adam'    # 'adam' / 'sgd'
    device = 'cuda'             # 'cuda' if a GPU is available
    scheduler_name = None      # None / 'cosine' / 'plateau'
    early_stop_patience = None  # None = 不早停；内部 val 存在时建议 2~3
    best_epoch = 0
    best_val_loss = float('inf')
    loss_history = None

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
                             bidirectional=self.bidirectional,
                             # nn.RNN warns that dropout is ignored for a single layer
                             dropout=self.dropout if self.num_layers > 1 else 0.0)

        feat_dim = self.hidden_dim * (2 if self.bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity(),
            nn.Linear(feat_dim, self.num_classes))
        self._built = True

    # ---- forward ------------------------------------------------------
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
            # words that were not found keep the nn.Embedding init
            init = self.embedding.weight.detach().clone()
            init[:matrix.shape[0]] = torch.from_numpy(matrix)
            self.embedding.weight.copy_(init)

    def _features(self, x):
        """(N, L) token ids -> (N, L, D) contextual states, plus the true lengths"""
        lengths = (x != self.pad_index).sum(dim=1).clamp(min=1)
        emb = self.embed_dropout(self.embedding(x))

        # the loader right pads, so the forward direction would be fine unpacked.
        # packing is still needed: for a bidirectional cell the backward pass
        # would otherwise start from the padding and pollute every real position.
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True,
                                                  total_length=x.size(1))
        return out, lengths

    def _pool(self, out, lengths, x):
        if self.pooling == 'mean':
            mask = (x != self.pad_index).unsqueeze(-1).float()
            return (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        if self.pooling == 'max':
            mask = (x != self.pad_index).unsqueeze(-1)
            return out.masked_fill(~mask, -1e4).max(dim=1).values

        # 'last': the state at the final real token, NOT out[:, -1] (that is padding)
        index = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(-1))
        return out.gather(1, index).squeeze(1)

    def forward(self, x):
        """forward propagation"""
        out, lengths = self._features(x)
        return self.classifier(self._pool(out, lengths, x))

    # ---- helpers ------------------------------------------------------
    def _set_mode(self, training):
        # do NOT call self.eval(): nn.Module.eval() is implemented as self.train(False),
        # and self.train is overridden below with the signature (x, y)
        nn.Module.train(self, training)

    def _compute_loss(self, logits, target):
        if self.loss_func == 'nll':
            return nn.NLLLoss()(torch.log_softmax(logits, dim=1), target)
        return nn.CrossEntropyLoss()(logits, target)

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
            total_loss, correct = 0.0, 0
            for i in range(0, len(X), 512):
                logits = self.forward(X[i:i + 512])
                total_loss += self._compute_loss(logits, Y[i:i + 512]).item() * len(logits)
                correct += (logits.argmax(dim=1) == Y[i:i + 512]).sum().item()
        self._set_mode(True)
        return total_loss / len(X), correct / len(X)

    # ---- template interface -------------------------------------------
    def train(self, x, y):
        X = torch.as_tensor(x, dtype=torch.long, device=self.device)
        Y = torch.as_tensor(y, dtype=torch.long, device=self.device)
        optimizer = self._make_optimizer()
        scheduler = self._make_scheduler(optimizer)
        best_loss, best_epoch, best_state, bad = float('inf'), 0, None, 0

        # Setting_Train_Test injects an internal validation split when the loader cut
        # one out of train; otherwise the test split plays that role. Either way the
        # curve below is a held-out curve, and the checkpoint is chosen on it.
        monitor_key = 'val' if (self.data and 'val' in self.data) else 'test'
        monitor = self.data[monitor_key]
        mon_label = 'val' if monitor_key == 'val' else 'test'
        mon_X = torch.as_tensor(monitor['X'], dtype=torch.long, device=self.device)
        mon_Y = torch.as_tensor(monitor['Y'], dtype=torch.long, device=self.device)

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

                bs = len(idx)
                epoch_loss += loss.item() * bs
                epoch_correct += (logits.argmax(dim=1) == yb).sum().item()
                epoch_total += bs

            self.loss_history['train_loss'].append(epoch_loss / epoch_total)
            self.loss_history['train_acc'].append(epoch_correct / epoch_total)
            self.loss_history['lr'].append(optimizer.param_groups[0]['lr'])

            message = (f'epoch {epoch + 1:02d}/{self.max_epoch} | '
                       f'loss {epoch_loss / epoch_total:.4f} | '
                       f'train acc {epoch_correct / epoch_total:.4f}')

            early_stop = False
            test_loss, test_acc = self._evaluate(mon_X, mon_Y)
            # the keys stay test_* on purpose: script_plot_curves.py and
            # script_load_result.py read them by name, only their meaning changes
            self.loss_history['test_loss'].append(test_loss)
            self.loss_history['test_acc'].append(test_acc)
            message += f' | {mon_label} loss {test_loss:.4f} | {mon_label} acc {test_acc:.4f}'

            if test_loss < best_loss - 1e-4:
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

            print(message)
            if early_stop:
                print(f'--early stop at epoch {epoch + 1}: no {mon_label} improvement '
                      f'for {bad} epochs')
                break

        # the last epoch is usually the overfitted one, so test on the best checkpoint
        if best_state is not None and best_epoch != len(self.loss_history['train_loss']):
            self.load_state_dict(best_state)
            print(f'--restored best weights from epoch {best_epoch} '
                  f'({mon_label} loss {best_loss:.4f})')
        self.best_epoch, self.best_val_loss = best_epoch, best_loss

    def test(self, x):
        self._set_mode(False)
        predictions = []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                xb = torch.as_tensor(x[i:i + 512], dtype=torch.long, device=self.device)
                predictions.append(self.forward(xb).argmax(dim=1).cpu().numpy())
        # hand numpy arrays back so that sklearn metrics / pickle stay plain
        return np.concatenate(predictions)

    def run(self):
        self._build()
        self.to(self.device)
        self.reset()  # every run starts from freshly initialised weights
        self._load_pretrained()  # ... except the embedding, which reset() just wiped
        self.loss_history = {'train_loss': [], 'train_acc': [],
                             'test_loss': [], 'test_acc': [], 'lr': []}

        params = sum(p.numel() for p in self.parameters())
        print(f'{self.method_name}: cell={self.cell_type}, emb={self.embedding_dim}, '
              f'hidden={self.hidden_dim}, layers={self.num_layers}, '
              f'bidirectional={self.bidirectional}, pooling={self.pooling}, '
              f'dropout={self.dropout} | vocab={len(self.vocab)} | params={params:,}')
        print('--start training...')
        self.train(self.data['train']['X'], self.data['train']['Y'])
        print('--start testing...')
        pred_Y = self.test(self.data['test']['X'])

        return {'pred_Y': pred_Y, 'true_Y': self.data['test']['Y'],
                'loss_history': self.loss_history}

    def reset(self):
        for m in self.modules():
            # nn.Embedding / nn.RNN / nn.LSTM / nn.GRU also expose reset_parameters();
            # forgetting them here would keep the weights of the previous run
            if isinstance(m, (nn.Linear, nn.Embedding, nn.RNN, nn.LSTM, nn.GRU)):
                m.reset_parameters()
