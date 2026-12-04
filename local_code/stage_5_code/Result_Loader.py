'''
Concrete ResultModule class for a specific experiment ResultModule output
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.result import result
import glob
import os
import pickle


class Result_Loader(result):
    data = None
    fold_count = None
    result_destination_folder_path = None
    result_destination_file_name = None

    def load(self):
        '''read back what Result_Saver wrote, e.g. result/stage_5_result/gcn_cora'''
        print('loading results...')
        path = self._resolve_path()
        if not os.path.isfile(path):
            raise FileNotFoundError(self._missing_file_message(path))
        with open(path, 'rb') as f:
            self.data = pickle.load(f)
        return self.data

    def _resolve_path(self):
        folder = self.result_destination_folder_path or ''
        if folder and not folder.endswith(os.sep):
            folder += os.sep
        return f'{folder}{self.result_destination_file_name}_{self.fold_count}'

    @staticmethod
    def _missing_file_message(path):
        '''listing what does exist beats a bare FileNotFoundError: 9 times out of 10
        the prefix or the tag is wrong, not the folder'''
        folder = os.path.dirname(path)
        existing = sorted(os.path.basename(p) for p in glob.glob(os.path.join(folder, '*'))
                          if os.path.isfile(p))
        listing = ', '.join(existing[:12]) if existing else '(folder is empty or missing)'
        return (f'{path} does not exist\n'
                f'files found in {folder or "."}: {listing}')
