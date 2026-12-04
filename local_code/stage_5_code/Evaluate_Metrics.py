'''
Concrete Evaluate class for the Stage 5 node classification metrics
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import numpy as np
from local_code.base_class.evaluate import evaluate
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score,
                             recall_score)


class Evaluate_Metrics(evaluate):
    data = None
    # the citation graphs are imbalanced (cora: 818 Neural_Networks vs 180
    # Rule_Learning), so the averaged numbers are weighted by class support
    average = 'weighted'
    # label id -> class name, injected by Setting_Train_Test before evaluate()
    class_names = None
    # the per class table is printed after every run; a 15 configuration sweep
    # turns that into 15 identical headers, so the sweep switches it off
    verbose = True

    def evaluate(self):
        print('evaluating performance...')
        y_true = np.asarray(self.data['true_Y'])
        y_pred = np.asarray(self.data['pred_Y'])

        # label ids are 0..C-1 as built by the loader; passing them explicitly keeps
        # the per class rows aligned with the names, and keeps a class that the model
        # never predicts from silently disappearing
        if self.class_names:
            labels = list(range(len(self.class_names)))
        else:
            labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0)

        per_class = {}
        for i, label_id in enumerate(labels):
            name = self.class_names[i] if self.class_names and i < len(self.class_names) else str(label_id)
            per_class[name] = {'precision': float(precision[i]), 'recall': float(recall[i]),
                               'f1': float(f1[i]), 'support': int(support[i])}

        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, labels=labels,
                                               average=self.average, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, labels=labels,
                                         average=self.average, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, labels=labels,
                                 average=self.average, zero_division=0)),
            # macro treats every class equally, which is the number to quote when
            # discussing the small classes; weighted is the headline number
            'f1_macro': float(f1_score(y_true, y_pred, labels=labels,
                                       average='macro', zero_division=0)),
            'average': self.average,
            'classes': list(per_class.keys()),
            'per_class': per_class,
            'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        }

        if self.verbose:
            self._print_per_class(per_class, metrics)
        return metrics

    @staticmethod
    def _print_per_class(per_class, metrics):
        width = max(len(name) for name in per_class)
        print(f'{"class":<{width}}  {"P":>7}{"R":>8}{"F1":>8}{"n":>7}')
        for name, row in per_class.items():
            print(f'{name:<{width}}  {row["precision"]:>7.4f}{row["recall"]:>8.4f}'
                  f'{row["f1"]:>8.4f}{row["support"]:>7}')
        print(f'{"-" * (width + 30)}')
        print(f'{"accuracy":<{width}}  {"":>7}{"":>8}{metrics["accuracy"]:>8.4f}'
              f'{sum(r["support"] for r in per_class.values()):>7}')
        print(f'weighted avg{"":<{max(width - 12, 0)}}  {metrics["precision"]:>7.4f}'
              f'{metrics["recall"]:>8.4f}{metrics["f1"]:>8.4f}')
        print(f'macro F1{"":<{max(width - 8, 0)}}  {"":>7}{"":>8}{metrics["f1_macro"]:>8.4f}')
