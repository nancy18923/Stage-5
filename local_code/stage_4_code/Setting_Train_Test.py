"""
Concrete SettingModule class for a specific experimental SettingModule
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.setting import setting
import time


class Setting_Train_Test(setting):
    test_dataset = None

    # tag appended to the result file name. keep it None to fall back on the dataset name;
    # set it explicitly (e.g. 'orl_k5') when several configurations
    # of the same dataset are compared, otherwise the result files overwrite
    result_tag = None
    verbose = True

    def load_run_save_evaluate(self):
        if self.test_dataset is None:
            raise ValueError('test_dataset is not assigned, set it before calling load_run_save_evaluate()')

        # load dataset
        print('--loading training set...')
        train_data = self.dataset.load()
        print('--loading test set...')
        test_data = self.test_dataset.load()

        self.method.data = {'train': {'X': train_data['X'], 'Y': train_data['Y']},
                            'test': {'X': test_data['X'], 'Y': test_data['Y']}}
        if getattr(self.dataset, 'val_data', None):
            self.method.data['val'] = self.dataset.val_data

        # run MethodModule
        start_time = time.time()
        learned_result = self.method.run()
        running_time = time.time() - start_time

        # fill the timing fields declared in the base class
        self.method.method_start_time = start_time
        self.method.method_stop_time = start_time + running_time
        self.method.method_running_time = running_time

        # evaluate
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
                print('--' + self._history_summary(learned_result.get('loss_history')))

        return metrics

    @staticmethod
    def _history_summary(loss_history, digits=4):
        """one line summary of the last recorded epoch.

        The same key 'test_acc' means two different things: a classification
        accuracy, or the next token hit rate of a language model. The two are
        told apart by 'test_ppl', which only a language model records -- the
        metric names are kept identical on purpose, so that the plot and result
        scripts work on both tasks without a flag. Missing keys are skipped
        instead of raising, a method is free to record only what it has.
        """
        if not isinstance(loss_history, dict) or not loss_history.get('train_loss'):
            return 'epochs recorded: 0'

        parts = [f'epochs recorded: {len(loss_history["train_loss"])}',
                 f'final train loss {loss_history["train_loss"][-1]:.{digits}f}']

        test_acc = loss_history.get('test_acc') or []
        if test_acc:
            # a language model is validated on the held out split, a classifier is
            # tested on the test split, so the label follows the task
            label = 'final val token acc' if loss_history.get('test_ppl') else 'final test acc'
            parts.append(f'{label} {test_acc[-1]:.{digits}f}')

        test_ppl = loss_history.get('test_ppl') or []
        if test_ppl:
            parts.append(f'final val ppl {test_ppl[-1]:.2f}')

        return ' | '.join(parts)

    def _resolve_result_tag(self):
        if self.result_tag is not None:
            return self.result_tag
        if self.dataset is not None and self.dataset.dataset_name:
            return self.dataset.dataset_name
        return 'stage 4'
