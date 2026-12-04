'''
Concrete IO class for a specific dataset
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD

from local_code.base_class.dataset import dataset
import torch
import numpy as np
import scipy.sparse as sp

class Dataset_Loader(dataset):
    data = None
    dataset_name = None

    # filled by load(), read by script_data_loader.py and by the report
    stats = None
    classes = None
    num_classes = None

    def __init__(self, seed=None, dName=None, dDescription=None):
        super(Dataset_Loader, self).__init__(dName, dDescription)

    def adj_normalize(self, mx):
        """normalize sparse matrix"""
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -0.5).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        mx = r_mat_inv.dot(mx).dot(r_mat_inv)
        return mx

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        try:
            # the matrix comes from scipy, so the indices are known to be valid;
            # opting out explicitly silences the "invariant checks disabled" warning
            return torch.sparse_coo_tensor(indices, values, shape, check_invariants=False)
        except TypeError:
            # check_invariants does not exist in older torch releases
            return torch.sparse_coo_tensor(indices, values, shape)

    def encode_onehot(self, labels):
        """One hot encode the string labels, with a reproducible class order.

        The course template uses set(labels); a python set has no defined order,
        so the class index assigned to e.g. 'Neural_Networks' changes between
        runs and machines. The accuracy is unaffected, but the per class numbers
        and any class name quoted in the report could not be matched back to the
        label ids. sorted() makes the mapping deterministic (alphabetical here).

        returns (onehot_labels, classes) where classes[i] is the name of label id i
        """
        classes = sorted(str(label) for label in set(labels))
        classes_dict = {c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)}
        onehot_labels = np.array(list(map(classes_dict.get, labels)), dtype=np.int32)
        return onehot_labels, classes

    def load(self):
        """Load citation network dataset"""
        print('Loading {} dataset...'.format(self.dataset_name))

        # ---- node file: node id, feature values, class label ----
        idx_features_labels = np.genfromtxt("{}/node".format(self.dataset_source_folder_path), dtype=np.dtype(str))
        features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
        # csr_matrix(dense) does NOT drop the zeros when it converts the string
        # column to float, so the matrix keeps a value for every (node, word) pair
        # and nnz equals rows*cols. eliminate_zeros() makes the matrix genuinely
        # sparse (cora: 1.3% non zeros instead of 100%) and fixes the reported
        # feature_nonzero_ratio; it does not change a single value.
        features.eliminate_zeros()
        onehot_labels, classes = self.encode_onehot(idx_features_labels[:, -1])
        self.classes = classes
        self.num_classes = len(classes)

        # ---- link file: two node ids per line, one direction per line ----
        idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
        idx_map = {j: i for i, j in enumerate(idx)}
        reverse_idx_map = {i: j for i, j in enumerate(idx)}
        edges_unordered = np.genfromtxt("{}/link".format(self.dataset_source_folder_path), dtype=np.int32)
        # a link file with a single line would come back as shape (2,), which breaks
        # every later edges[:, 0] / reshape() below
        edges_unordered = np.atleast_2d(edges_unordered)
        raw_edge_count = int(edges_unordered.shape[0])

        # ---- self loops ----
        # They are dropped here and re-added exactly once by the sp.eye() below.
        # citeseer ships 124 of them: keeping both would give those diagonal
        # entries weight 2 before normalization (observable as adj values of 2.0,
        # since a node whose only neighbour is itself normalizes to 1*2*1 = 2).
        is_self_loop = edges_unordered[:, 0] == edges_unordered[:, 1]
        n_self_loops = int(is_self_loop.sum())
        edges_unordered = edges_unordered[~is_self_loop]

        # every endpoint has to exist in the node file, otherwise idx_map.get
        # silently returns None and the int32 cast below blows up with a
        # meaningless error
        unknown = edges_unordered[~np.isin(edges_unordered, idx)]
        if unknown.size:
            raise ValueError('{} link file references node ids that are missing from the node file, '
                             'e.g. {}'.format(self.dataset_name, unknown.flatten()[:5].tolist()))

        edges = np.array(list(map(idx_map.get, edges_unordered.flatten())), dtype=np.int32).reshape(edges_unordered.shape)
        adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])), shape=(onehot_labels.shape[0], onehot_labels.shape[0]), dtype=np.float32)
        # coo sums repeated (u, v) lines, so a duplicated citation would end up with
        # weight 2; the graph is unweighted, force every entry back to 1
        adj = adj.tocsr()
        adj.data[:] = 1.0
        unique_directed_edges = int(adj.nnz)
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        # symmetric and diagonal-free at this point, so every undirected edge is
        # stored twice; counting the raw link lines instead would understate cora
        # (5429 lines, but only 5278 distinct pairs)
        undirected_edges = int(adj.nnz // 2)
        norm_adj = self.adj_normalize(adj + sp.eye(adj.shape[0]))

        # ---- graph statistics (degree / adjacency sanity, used by the report) ----
        degree = np.asarray(adj.sum(1)).flatten()
        self.stats = {
            'dataset': self.dataset_name,
            'num_nodes': int(onehot_labels.shape[0]),
            'num_features': int(features.shape[1]),
            'num_classes': self.num_classes,
            'classes': list(classes),
            'class_counts': {c: int((idx_features_labels[:, -1] == c).sum()) for c in classes},
            'raw_edges': raw_edge_count,
            'self_loops_dropped': n_self_loops,
            'unique_directed_edges': unique_directed_edges,
            'duplicate_directed_edges': raw_edge_count - n_self_loops - unique_directed_edges,
            'undirected_edges': undirected_edges,
            'isolated_nodes': int((degree == 0).sum()),
            'degree_min': int(degree.min()),
            'degree_max': int(degree.max()),
            'degree_mean': float(degree.mean()),
            'degree_median': float(np.median(degree)),
            'feature_nonzero_ratio': float(features.nnz / (features.shape[0] * features.shape[1])),
            'adj_nnz': int(norm_adj.nnz),
            'adj_min_value': float(norm_adj.data.min()),
            'adj_max_value': float(norm_adj.data.max()),
            'adj_has_nan': bool(np.isnan(norm_adj.data).any()),
            'adj_symmetric': bool(abs(norm_adj - norm_adj.T).max() <= 1e-6),
        }

        # convert to pytorch tensors
        features = torch.FloatTensor(np.array(features.todense()))
        labels = torch.LongTensor(np.where(onehot_labels)[1])
        adj = self.sparse_mx_to_torch_sparse_tensor(norm_adj)

        # the following part, you can either put them into the setting class or you can leave them in the dataset loader
        # the following train, test, val index are just examples, sample the train, test according to project requirements
        if self.dataset_name == 'cora':
            idx_train = range(140)
            idx_test = range(200, 1200)
            idx_val = range(1200, 1500)
        elif self.dataset_name == 'citeseer':
            idx_train = range(120)
            idx_test = range(200, 1200)
            idx_val = range(1200, 1500)
        elif self.dataset_name == 'pubmed':
            idx_train = range(60)
            idx_test = range(6300, 7300)
            idx_val = range(6000, 6300)
        #---- cora-small is a toy dataset I hand crafted for debugging purposes ---
        elif self.dataset_name == 'cora-small':
            idx_train = range(5)
            idx_val = range(5, 10)
            idx_test = range(5, 10)
        else:
            raise ValueError('no train/val/test split is defined for dataset "{}"'.format(self.dataset_name))

        # the split is index based, so it has to be checked against the number of
        # nodes in the file -- pubmed has 19717 nodes while the test range stops at 7300
        for split_name, split_range in (('train', idx_train), ('val', idx_val), ('test', idx_test)):
            if max(split_range) >= self.stats['num_nodes']:
                raise ValueError('{} {} split stops at index {} but the dataset only has {} nodes'
                                 .format(self.dataset_name, split_name, max(split_range), self.stats['num_nodes']))

        idx_train = torch.LongTensor(idx_train)
        idx_val = torch.LongTensor(idx_val)
        idx_test = torch.LongTensor(idx_test)
        # get the training nodes/testing nodes
        # train_x = features[idx_train]
        # val_x = features[idx_val]
        # test_x = features[idx_test]
        # print(train_x, val_x, test_x)

        train_test_val = {'idx_train': idx_train, 'idx_test': idx_test, 'idx_val': idx_val}
        graph = {'node': idx_map, 'edge': edges, 'X': features, 'y': labels,
                 'classes': list(classes), 'num_classes': self.num_classes,
                 'utility': {'A': adj, 'reverse_idx': reverse_idx_map}}
        # kept on the object as well: every other stage loader does the same, and it
        # lets a script inspect the graph after a single load() call
        self.data = {'graph': graph, 'train_test_val': train_test_val, 'stats': self.stats}
        return self.data
