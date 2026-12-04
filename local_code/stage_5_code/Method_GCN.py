"""
Concrete MethodModule class for the Stage 5 graph convolution (GCN) model

The graph is fed whole to the network: one forward pass computes the logits of
every node, and only the training nodes contribute to the loss. The unlabelled
nodes are not ignored, they take part in the message passing, which is what makes
this a semi supervised node classification task.
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.method import method

import copy
import torch
from torch import nn


def resolve_device(device='auto'):
    """'auto' -> cuda when a GPU is available, cpu otherwise.

    MPS (apple chips) is deliberately not selected: torch.sparse.mm has no MPS
    kernel, so the adjacency product would raise. A mac still gets correct
    results, just on the cpu.
    """
    if device not in (None, 'auto'):
        return device
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


class GraphConvolution(nn.Module):
    """One GCN layer, H' = A_hat @ H @ W + b  (Kipf & Welling, ICLR 2017).

    A plain nn.Linear cannot be used here: the adjacency product has to sit
    between the node features and the weight, so the layer owns its parameter.
    """

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        # glorot (xavier) uniform as in the paper, bias starts at zero
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        support = torch.mm(x, self.weight)
        if adj.is_sparse:
            # torch.sparse.mm wants a coo matrix on the cuda backend
            adj = adj if adj.layout == torch.sparse_coo else adj.to_sparse_coo()
            out = torch.sparse.mm(adj, support)
        else:
            out = torch.mm(adj, support)
        if self.bias is not None:
            out = out + self.bias
        return out


class Method_GCN(method, nn.Module):
    data = None

    # ---- data spec, filled from data by _build() ----------------------
    num_features = None
    num_classes = None

    # ---- architecture: every knob below is for the ablation study -----
    hidden_dim = 16            # 16 in the GCN paper, enough for all three datasets
    num_layers = 2             # total gcn layers, the last one produces the logits
    dropout = 0.5
    use_bias = True
    # Kipf & Welling 2017, sec 5.2: "we (...) (row-)normalize input feature vectors"
    normalize_features = True

    # ---- training ----------------------------------------------------
    max_epoch = 200
    learning_rate = 0.01
    weight_decay = 5e-4
    optimizer_name = 'adam'    # 'adam' / 'sgd'
    # Kipf & Welling 2017 apply the L2 penalty to the first layer only
    # ("L2 regularization factor for the first GCN layer", sec 5.2; the reference
    # implementation does `for var in self.layers[0].vars: loss += wd * l2(var)`).
    # The second layer is the one that memorises the 140-1200 training nodes, so
    # penalising it as well costs ~0.3 points on cora and citeseer; on pubmed
    # (60 labels, 3 classes) the extra shrinkage is worth ~0.4 points the other
    # way. The default follows the paper, --l2-all-layers reproduces the other.
    l2_first_layer_only = True
    restore_best = True        # predict with the weights of the best validation epoch
    # Kipf & Welling 2017, sec 5.2: stop after 10 epochs without validation *loss* improvement
    early_stopping = True
    patience = 10
    # which validation quantity decides the returned weights.
    #   'val_loss' -> the paper's protocol, valid when val and test are drawn the
    #                 same way (the random-split runs)
    #   'val_acc'  -> for the fixed index split that ships with the course loader,
    #                 whose val block (idx 1200..1500) is not drawn like the test
    #                 block; on citeseer the val loss is lowest at epoch 1 and
    #                 selecting on it would throw away a 0.69 model for a 0.58 one
    monitor = 'val_loss'
    log_every = 10
    device = 'auto'            # 'auto' -> cuda if available, else cpu

    loss_history = None
    best_epoch = 0
    best_val_acc = 0.0
    best_val_loss = 0.0

    def __init__(self, mName, mDescription):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        self._built = False
        self.embeddings = None      # (N, hidden_dim) node embeddings, filled by test()
        self.adj = None
        self.train_idx = None
        self.val_idx = None
        self.test_idx = None

    # ---- data unpacking -------------------------------------------------
    def _unpack(self):
        """Accept either the loader output or an already flattened dict.

        loader output : {'graph': {'X', 'y', 'utility': {'A'}}, 'train_test_val': {...}}
        flat          : {'X', 'y', 'A', 'idx_train', 'idx_val', 'idx_test'}
        """
        data = self.data
        if 'graph' in data:
            graph = data['graph']
            splits = data['train_test_val']
            return (graph['X'], graph['y'], graph['utility']['A'],
                    splits['idx_train'], splits['idx_val'], splits['idx_test'])
        return (data['X'], data['y'], data['A'],
                data['idx_train'], data['idx_val'], data['idx_test'])

    def _build(self):
        if self._built:
            return
        X, y, adj, idx_train, idx_val, idx_test = self._unpack()

        self.num_features = int(X.shape[1])
        self.num_classes = int(y.max().item()) + 1

        # the adjacency is a constant of the graph, it is moved to the device once
        self.adj = adj if torch.is_tensor(adj) else torch.as_tensor(adj)
        if self.adj.dtype != torch.float32:
            self.adj = self.adj.float()

        self.train_idx = torch.as_tensor(idx_train, dtype=torch.long)
        self.val_idx = torch.as_tensor(idx_val, dtype=torch.long)
        self.test_idx = torch.as_tensor(idx_test, dtype=torch.long)

        # row sum -> 1; a common trick for the binary bag-of-words features
        self.feature_scale = X.sum(dim=1, keepdim=True).clamp(min=1.0) \
            if self.normalize_features else None

        dims = [self.num_features] + [self.hidden_dim] * (self.num_layers - 1) + [self.num_classes]
        self.layers = nn.ModuleList(
            GraphConvolution(dims[i], dims[i + 1], bias=self.use_bias)
            for i in range(len(dims) - 1))
        self._built = True

    # ---- forward --------------------------------------------------------
    def _hidden(self, x, adj):
        """input dropout + every layer but the classifier (the node embeddings)"""
        h = self._drop(x)
        for layer in self.layers[:-1]:
            h = self._drop(torch.relu(layer(h, adj)))
        return h

    def forward(self, x, adj):
        """node features + normalized adjacency -> class logits"""
        return self.layers[-1](self._hidden(x, adj), adj)

    def _drop(self, h):
        # self.training is the nn.Module flag; self.train is shadowed by the
        # template method below, so nn.functional.dropout must be told explicitly
        return nn.functional.dropout(h, p=self.dropout, training=self.training)

    # ---- helpers --------------------------------------------------------
    def _set_mode(self, training):
        # do NOT call self.eval(): nn.Module.eval() is implemented as self.train(False),
        # and train() is overridden below with the template signature (X, Y)
        nn.Module.train(self, training)

    def _compute_loss(self, logits, target):
        return nn.CrossEntropyLoss()(logits, target)

    def _make_optimizer(self):
        decayed = self.layers[0].weight if self.l2_first_layer_only else None
        if self.optimizer_name == 'sgd':
            if decayed is not None:
                return torch.optim.SGD(self._param_groups(decayed), lr=self.learning_rate,
                                       momentum=0.9)
            return torch.optim.SGD(self.parameters(), lr=self.learning_rate,
                                   momentum=0.9, weight_decay=self.weight_decay)
        if decayed is not None:
            return torch.optim.Adam(self._param_groups(decayed), lr=self.learning_rate)
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate,
                                weight_decay=self.weight_decay)

    def _param_groups(self, decayed):
        """one group carries the L2 penalty, every other tensor is left alone.

        torch applies weight_decay through the gradient, so splitting the
        parameters into two groups is exactly the paper's "penalise the first
        layer" rule, without touching the loss that is reported.
        """
        rest = [p for p in self.parameters() if p is not decayed]
        return [{'params': [decayed], 'weight_decay': self.weight_decay},
                {'params': rest, 'weight_decay': 0.0}]

    def _features_on_device(self, X):
        X = X.to(self.device)
        if self.feature_scale is not None:
            X = X / self.feature_scale.to(self.device)
        return X

    def _evaluate(self, X, Y):
        """one forward pass over the whole graph, then read the three slices off it"""
        self._set_mode(False)
        with torch.no_grad():
            logits = self.forward(X, self.adj)
        self._set_mode(True)

        stats = {}
        for name, idx in (('train', self.train_idx), ('val', self.val_idx), ('test', self.test_idx)):
            part, target = logits[idx], Y[idx]
            stats[name + '_loss'] = self._compute_loss(part, target).item()
            stats[name + '_acc'] = (part.argmax(dim=1) == target).float().mean().item()
        return stats

    # ---- template interface ---------------------------------------------
    def train(self, X, Y):
        X = self._features_on_device(X)
        Y = Y.to(self.device)
        optimizer = self._make_optimizer()

        lower_is_better = self.monitor == 'val_loss'
        self.best_val_acc, self.best_epoch, best_state = -1.0, 0, None
        self.best_val_loss = float('inf')
        best_score = float('inf') if lower_is_better else -float('inf')
        bad_epochs = 0
        for epoch in range(self.max_epoch):
            self._set_mode(True)
            logits = self.forward(X, self.adj)
            # only the labelled training nodes are supervised; the rest of the graph
            # still takes part in the message passing above
            loss = self._compute_loss(logits[self.train_idx], Y[self.train_idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            stats = self._evaluate(X, Y)
            self.loss_history['train_loss'].append(loss.item())
            for key in ('train_acc', 'val_loss', 'val_acc', 'test_loss', 'test_acc'):
                self.loss_history[key].append(stats[key])

            # the model that is returned is the one that is best on `monitor`.
            # Accuracy is only recorded for the report either way.
            score = stats[self.monitor]
            improved = (score < best_score - 1e-4) if lower_is_better \
                else (score > best_score + 1e-6)
            if improved:
                best_score = score
                self.best_val_loss = stats['val_loss']
                self.best_val_acc = stats['val_acc']
                self.best_epoch = epoch + 1
                bad_epochs = 0
                if self.restore_best:
                    best_state = copy.deepcopy(self.state_dict())
            else:
                bad_epochs += 1

            if epoch == 0 or (self.log_every and (epoch + 1) % self.log_every == 0):
                print(f'epoch {epoch + 1:03d}/{self.max_epoch} | loss {loss.item():.4f} | '
                      f'train {stats["train_acc"]:.4f} | val {stats["val_acc"]:.4f} | '
                      f'test {stats["test_acc"]:.4f}')

            if self.early_stopping and bad_epochs >= self.patience:
                print(f'--early stop at epoch {epoch + 1}: validation loss did not '
                      f'improve for {self.patience} epochs')
                break

        if self.restore_best and best_state is not None:
            self.load_state_dict(best_state)
            print(f'--restored the weights of epoch {self.best_epoch} '
                  f'(best val loss {self.best_val_loss:.4f}, val acc {self.best_val_acc:.4f})')

    def test(self, idx):
        """predictions for the nodes listed in idx, as a numpy array of class ids"""
        idx = torch.as_tensor(idx, dtype=torch.long)
        self._set_mode(False)
        with torch.no_grad():
            X, _, _, _, _, _ = self._unpack()
            X = self._features_on_device(X)
            hidden = self._hidden(X, self.adj)
            logits = self.layers[-1](hidden, self.adj)
            predictions = logits[idx.to(self.device)].argmax(dim=1).cpu().numpy()
            # kept for the "graph embedding" part of the report
            self.embeddings = hidden.cpu().numpy() if len(self.layers) > 1 else None
        self._set_mode(True)
        return predictions

    def predict_proba(self, idx):
        """softmax probabilities of the nodes in idx, shape (len(idx), num_classes)

        test() only returns the argmax, which is all a single run needs. Two runs
        that only differ in their weight initialisation can be combined by
        averaging these probabilities, and that is not the same as voting on the
        labels -- a 0.9 / 0.1 split counts more than a 0.4 / 0.35 one.
        """
        idx = torch.as_tensor(idx, dtype=torch.long).to(self.device)
        self._set_mode(False)
        with torch.no_grad():
            X, _, _, _, _, _ = self._unpack()
            logits = self.forward(self._features_on_device(X), self.adj)
            prob = nn.functional.softmax(logits[idx], dim=1)
        self._set_mode(True)
        return prob.cpu().numpy()

    def run(self):
        self.device = resolve_device(self.device)
        self._build()
        self.to(self.device)
        self.adj = self.adj.to(self.device)
        self.reset()  # every run starts from freshly initialised weights

        X, Y, _, _, _, _ = self._unpack()
        self.loss_history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [],
                             'test_loss': [], 'test_acc': []}

        params = sum(p.numel() for p in self.parameters())
        print(f'{self.method_name}: layers={self.num_layers}, hidden={self.hidden_dim}, '
              f'dropout={self.dropout}, bias={self.use_bias} | '
              f'{self.num_features} in -> {self.num_classes} out | params={params:,} | '
              f'device={self.device}')
        print(f'--splits: train {len(self.train_idx)}, val {len(self.val_idx)}, '
              f'test {len(self.test_idx)}')
        print('--start training...')
        self.train(X, Y)
        print('--start testing...')
        pred_Y = self.test(self.test_idx)
        true_Y = Y[self.test_idx].cpu().numpy()

        return {'pred_Y': pred_Y, 'true_Y': true_Y, 'loss_history': self.loss_history,
                'best_epoch': self.best_epoch, 'best_val_acc': self.best_val_acc}

    def reset(self):
        for module in self.modules():
            # GraphConvolution also exposes reset_parameters(); without it a second
            # run of the same object would start from the first run's weights
            if isinstance(module, (nn.Linear, GraphConvolution)):
                module.reset_parameters()
