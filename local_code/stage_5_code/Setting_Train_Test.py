"""
Concrete SettingModule class for the Stage 5 node classification setting

The graph is loaded once. Unlike stage 2-4 there is no separate train and test
dataset object: the three splits are index lists (idx_train / idx_val / idx_test)
into the same node matrix, so calling the loader twice would just parse the same
two files again. load_run_save_evaluate therefore loads a single dataset and runs
the whole graph pipeline from it.
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.setting import setting
import time


class Setting_Train_Test(setting):
    # tag appended to the result file name. keep it None to fall back on the dataset
    # name; set it explicitly (e.g. 'cora_h32') when several configurations of the
    # same dataset are compared, otherwise the result files overwrite each other
    result_tag = None
    # store the loader statistics next to the predictions: the report quotes them
    keep_dataset_stats = True
    verbose = True

    def load_run_save_evaluate(self):
        # load dataset -- once, the splits are indices into this single graph
        print('--loading the graph...')
        data = self.dataset.load()

        # Method_GCN accepts the loader output as is ({'graph', 'train_test_val'})
        self.method.data = data

        # run MethodModule
        start_time = time.time()
        learned_result = self.method.run()
        running_time = time.time() - start_time

        # fill the timing fields declared in the base class
        self.method.method_start_time = start_time
        self.method.method_stop_time = start_time + running_time
        self.method.method_running_time = running_time

        # the class names travel with the result: the report quotes per class
        # numbers, and a pickled result without its label names cannot be read back
        class_names = getattr(self.dataset, 'classes', None)
        if isinstance(learned_result, dict):
            if class_names is not None:
                learned_result['classes'] = list(class_names)
            if self.keep_dataset_stats and getattr(self.dataset, 'stats', None) is not None:
                learned_result['dataset_stats'] = self.dataset.stats

        # evaluate
        self.evaluate.class_names = class_names
        self.evaluate.data = learned_result
        metrics = self.evaluate.evaluate()

        # save
        if isinstance(learned_result, dict):
            learned_result['metrics'] = metrics
        self.result.data = learned_result
        self.result.fold_count = self._resolve_result_tag()
        self.result.save()

        if self.verbose:
            print(f'--running time: {running_time:.1f}s')
            print(f'--result tag : {self.result.fold_count}')
            if isinstance(learned_result, dict):
                print('--' + self._history_summary(learned_result))

        return metrics

    @staticmethod
    def _history_summary(learned_result, digits=4):
        """one line summary of the run: epochs, last loss, final and best accuracy"""
        history = learned_result.get('loss_history') or {}
        train_loss = history.get('train_loss') or []
        if not train_loss:
            return 'epochs recorded: 0'

        parts = [f'epochs recorded: {len(train_loss)}',
                 f'final train loss {train_loss[-1]:.{digits}f}']

        test_acc = history.get('test_acc') or []
        if test_acc:
            parts.append(f'final test acc {test_acc[-1]:.{digits}f}')

        # the GCN keeps the weights of the best validation epoch, so the epoch that
        # actually produced pred_Y is usually not the last one
        best_epoch, best_val = learned_result.get('best_epoch'), learned_result.get('best_val_acc')
        if best_epoch and best_val is not None:
            parts.append(f'best epoch {best_epoch} (val acc {best_val:.{digits}f})')

        return ' | '.join(parts)

    def _resolve_result_tag(self):
        if self.result_tag is not None:
            return self.result_tag
        if self.dataset is not None and self.dataset.dataset_name:
            return self.dataset.dataset_name
        return 'stage 5'
