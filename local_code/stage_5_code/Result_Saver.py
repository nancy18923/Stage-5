'''
Concrete ResultModule class for a specific experiment ResultModule output
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.result import result
import os
import pickle


class Result_Saver(result):
    data = None
    fold_count = None
    result_destination_folder_path = None
    result_destination_file_name = None

    def save(self):
        '''one file per (result name, tag), e.g. result/stage_5_result/gcn_cora'''
        print('saving results...')
        path = self._resolve_path()
        # the stage_5_result folder may not exist on a fresh clone
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.data, f)

    def _resolve_path(self):
        folder = self.result_destination_folder_path or ''
        # the template concatenates folder + file name, so a missing separator would
        # produce ...stage_5_resultgcn_cora; add it here instead of at every call site
        if folder and not folder.endswith(os.sep):
            folder += os.sep
        return f'{folder}{self.result_destination_file_name}_{self.fold_count}'
