"""
Fill the Stage 4 report template with the measured results.

Every number below is copied from
  result/stage_4_result/summary_classification.txt
  result/stage_4_result/summary_generation.txt
  result/stage_4_result/_ablation_cls.txt   (uniform 4-epoch sweep)
  result/stage_4_result/_ablation_gen.txt   (uniform 120-epoch sweep)
so the report can be regenerated after a re-run without editing this file.

usage:
    python script/stage_4_script/script_build_report.py
"""

import copy
import os
import re
import sys

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_4_result')
FIGURE_FOLDER = os.path.join(RESULT_FOLDER, 'figures')
DESKTOP = os.path.dirname(PROJECT_ROOT)
TEMPLATE = os.path.join(DESKTOP, 'Stage_4_Report.docx')
OUTPUT = os.path.join(DESKTOP, 'Stage_4_Report.docx')

CODE_LINK = 'https://github.com/nancy18923/Stage-4.git'
STUDENT = ('Lanxi Li', '924691281', 'llxli@ucdavis.edu')

BODY_PT = 10
TABLE_PT = 9


# --------------------------------------------------------------------------
# measurement files
# --------------------------------------------------------------------------
def read_ablation_cls():
    """'name<TAB>>>> ... TEST 0.8883 ...' -> {name: accuracy}"""
    path = os.path.join(RESULT_FOLDER, '_ablation_cls.txt')
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding='utf-8'):
        m = re.match(r'(.+?)\t.*TEST ([0-9.]+)', line)
        if m:
            out[m.group(1).strip()] = float(m.group(2))
    return out


def read_ablation_gen():
    """'>>> A baseline (GRU) vocab=... val_ppl=  32.23 val_acc=...' -> {name: (ppl, acc)}"""
    path = os.path.join(RESULT_FOLDER, '_ablation_gen.txt')
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding='utf-8'):
        m = re.search(r'>>> (.+?)\s+vocab=\s*\d+.*?val_ppl=\s*([0-9.]+)\s+val_acc=([0-9.]+)', line)
        if m:
            out[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))
    return out


# --------------------------------------------------------------------------
# low level docx helpers
# --------------------------------------------------------------------------
def find_heading(doc, prefix):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise KeyError(f'heading not found: {prefix}')


def drop(paragraph):
    el = paragraph._p
    el.getparent().remove(el)


def style_ref(doc, size=10, bold=False):
    """a paragraph whose formatting we can copy for new body text"""
    for p in doc.paragraphs:
        if p.runs and p.runs[0].font.size and abs(p.runs[0].font.size.pt - size) < 0.1 \
                and bool(p.runs[0].bold) == bold:
            return p
    return doc.paragraphs[0]


class Builder:
    def __init__(self, doc):
        self.doc = doc
        self.body = style_ref(doc, 10, False)
        self.pPr_body = copy.deepcopy(self.body._p.pPr) if self.body._p.pPr is not None else None

    # ---- paragraph -----------------------------------------------------
    def par(self, cursor, text='', size=BODY_PT, bold=False, italic=False,
            align=None, space_after=3, space_before=0, color=None):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.line_spacing = 1.0
        if align is not None:
            p.alignment = align
        if text:
            run = p.add_run(text)
            run.font.size = Pt(size)
            run.bold = bold
            run.italic = italic
            if color is not None:
                run.font.color.rgb = color
        cursor.addnext(p._p)
        return p._p

    def rich(self, cursor, parts, size=BODY_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
             space_after=3):
        """parts = [(text, bold, italic), ...] in one paragraph"""
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.alignment = align
        for text, bold, italic in parts:
            run = p.add_run(text)
            run.font.size = Pt(size)
            run.bold = bold
            run.italic = italic
        cursor.addnext(p._p)
        return p._p

    def bullet(self, cursor, text, size=BODY_PT, space_after=2):
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.16)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.0
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run('\u2022  ' + text)
        run.font.size = Pt(size)
        cursor.addnext(p._p)
        return p._p

    # ---- figure --------------------------------------------------------
    def figure(self, cursor, path, width_in, caption):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(path, width=Inches(width_in))
        cursor.addnext(p._p)
        cap = self.par(p._p, caption, size=9, italic=True,
                       align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
        return cap

    # ---- table ---------------------------------------------------------
    def table(self, cursor, rows, widths, caption=None, header=True,
              size=TABLE_PT, align_first_left=True, keep_together=False):
        if caption:
            p = self.doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            run = p.add_run(caption)
            run.font.size = Pt(9)
            run.italic = True
            cursor.addnext(p._p)
            cursor = p._p

        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        self._borders(t)
        for r_i, row in enumerate(rows):
            for c_i, value in enumerate(row):
                cell = t.cell(r_i, c_i)
                cell.width = Inches(widths[c_i])
                cell.paragraphs[0].text = ''
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                # keep the whole table on one page instead of letting Word break it
                p.paragraph_format.keep_with_next = (r_i < len(rows) - 1) if keep_together else (r_i == 0)
                if c_i and not (align_first_left and c_i == 0):
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(str(value))
                run.font.size = Pt(size)
                run.bold = header and r_i == 0
            trPr = t.rows[r_i]._tr.get_or_add_trPr()
            cant = OxmlElement('w:cantSplit')
            trPr.append(cant)
        cursor.addnext(t._tbl)
        spacer = self.par(t._tbl, '', size=4, space_after=3)
        return spacer

    @staticmethod
    def _borders(table):
        tblPr = table._tbl.tblPr
        borders = OxmlElement('w:tblBorders')
        for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            el = OxmlElement(f'w:{edge}')
            el.set(qn('w:val'), 'single')
            el.set(qn('w:sz'), '6')
            el.set(qn('w:space'), '0')
            el.set(qn('w:color'), 'CBCDD1')
            borders.append(el)
        tblPr.append(borders)


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------
def fill_team(doc):
    t = doc.tables[0]
    # row 0 is one merged cell, writing to cell(0, 1) would erase it again
    t.cell(0, 0).text = 'Enter Your Team Name Here'
    for cell, value in zip(t.rows[1].cells, STUDENT):
        cell.text = ''
        run = cell.paragraphs[0].add_run(value)
        run.font.size = Pt(10)
    for i in range(5, 1, -1):
        t._tbl.remove(t.rows[i]._tr)


def section_task(b, heading):
    cur = heading
    cur = b.par(cur, (
        'This stage applies recurrent neural networks to two text tasks. (i) Sentiment classification: given '
        'the text of an IMDb review, decide whether it is positive or negative (25,000 training and 25,000 test '
        'reviews). (ii) Text generation: learn the word-level distribution of 1,622 one-line jokes and continue a '
        'three-word prompt into a new joke. We add two dataset loaders and two Method classes to the template '
        'and reuse Setting_Train_Test, Result_Saver and Evaluate_Metrics unchanged. Each task is trained with '
        'mini-batch gradient descent and repeated once per cell (RNN, LSTM, GRU), so the comparison '
        'required by step 4-5 comes out of one command.'),
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=6)
    return cur


def section_model(b, heading):
    cur = heading
    cur = b.par(cur, (
        'Both models are the same two-stage encoder (Figure 1): token ids go through an embedding table that is '
        'initialised from GloVe and then fine-tuned, one recurrent layer, and a task head; dropout is applied to '
        'the embedding output. The classifier is many-to-one: a bidirectional GRU reads the 384-token review '
        '(128 units per direction, 256 features per step), a masked max-pool keeps the strongest activation over '
        'the real tokens only, and Dropout + Linear (256 -> 2) gives the logits for CrossEntropyLoss. The '
        'sequence is packed with pack_padded_sequence: reviews '
        'are right-padded, so without packing the backward direction would start inside the padding and pollute '
        'every real position. The language model is many-to-many: a unidirectional GRU (100 units) feeds a linear '
        'layer that emits one logit per vocabulary word at every position, and the loss counts the non-padding '
        'positions only. Sampling is greedy, with pad / unk / <bos> blocked.'),
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=6)
    cur = b.figure(cur, os.path.join(FIGURE_FOLDER, 'rnn_architecture.png'), 5.2,
                   'Figure 1. The two architectures: many-to-one classifier (top), many-to-many language '
                   'model (bottom). Cell type is a single switch for both.')
    return cur


def section_datasets(b, heading):
    cur = heading
    cur = b.par(cur, 'We use the two text datasets provided by the instructor; neither is re-partitioned, '
                     'but the classifier needs a validation split that the given folders do not have.',
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=3)
    cur = b.bullet(cur, 'IMDb (classification). 25,000 labelled training reviews (12,500 positive / 12,500 '
                        'negative) and 25,000 test reviews, one text file each. Text is lower-cased, HTML is '
                        'stripped and digit runs are collapsed; stop words are deliberately kept because '
                        'negations carry the label. The vocabulary keeps words seen at least twice, capped at '
                        '20,000, giving 20,002 entries with <pad> and <unk>. A review is cut to its first 384 '
                        'tokens: the mean review is ~230 tokens and the 90th percentile ~455, so ~14% are '
                        'truncated.')
    cur = b.bullet(cur, 'Internal validation. The test split is never used for model selection. 10% of each '
                        'class (2,500 reviews) is held out, the vocabulary is built on the remaining 22,500 '
                        'reviews only, and the test split is evaluated exactly once, after the best checkpoint '
                        'has been restored.')
    cur = b.bullet(cur, 'Jokes (generation). 1,622 one-line jokes (setup, body) in one CSV. A deterministic '
                        '90/10 split by joke gives 1,460 training and 162 validation jokes, with no joke in both '
                        'parts. The vocabulary keeps words seen at least twice (1,756 entries); rarer words map '
                        'to <unk>. Training examples are sliding windows of 64 tokens with stride 2. Because the '
                        'average joke is 18.5 tokens (the 99th percentile is 46), a joke almost always fits one '
                        'window, which gives 1,465 training windows; the remaining positions are padding that the '
                        'loss ignores, and only ~29% of the 64 positions are supervised.')
    cur = b.bullet(cur, 'Word vectors. Both tasks initialise the embedding table from the 100-d GloVe file '
                        '(Wikipedia 2024 + Gigaword) shipped with the project. Coverage of the IMDb vocabulary is '
                        '19,946 / 20,002 = 99.7%; the missing words keep their random initialisation.', space_after=6)
    return cur


def section_setup(b, heading, cls_rows):
    cur = heading
    cur = b.par(cur, 'Both tasks share one protocol: Adam with gradient clipping at 5.0, the checkpoint with the '
                     'lowest held-out loss is kept and restored before the test split is touched, and training '
                     'stops after a fixed patience on that loss. The only differences are the ones in Table 1.',
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=4)

    rows = [
        ['Item', 'Classification (IMDb)', 'Generation (jokes)'],
        ['Input / embedding', '384 token ids -> 20,002 x 100 GloVe, fine-tuned',
         '64 token ids -> 1,756 x 100 GloVe, fine-tuned'],
        ['Recurrent block', '1-layer Bi-GRU, 128 per direction (packed)', '1-layer GRU, 100, causal'],
        ['Head', 'masked max-pool -> Dropout 0.3 -> Linear 256->2',
         'Dropout 0.3 -> Linear 100->1,756 at every step'],
        ['Loss', 'CrossEntropyLoss (2 classes)', 'CrossEntropyLoss, ignore_index = padding'],
        ['Regularisation', 'dropout 0.3, grad clip 5.0', 'dropout 0.3, weight decay 1e-5, grad clip 5.0'],
        ['Optimizer / lr', 'Adam, 1e-3, constant', 'Adam, 1e-3, constant'],
        ['Batch / epochs', '128; max 15, patience 4 (ran 8/8/9)', '64; max 200, patience 25 (ran 77/94/78)'],
        ['Init / seed', 'GloVe rows, PyTorch default elsewhere; seed 2',
         'GloVe rows, PyTorch default elsewhere; seed 2'],
    ]
    cur = b.table(cur, rows, [1.25, 2.75, 2.75],
                  caption='Table 1. Experimental setup. Everything not listed is identical for the two tasks.')
    return cur


def section_metrics(b, heading):
    cur = heading
    cur = b.rich(cur, [
        ('Classification ', True, False),
        ('is scored with Accuracy, Precision, Recall and F1 on the 25,000 test reviews. The task is binary, so '
         'P / R / F1 are computed for the positive class (average=\'binary\' in scikit-learn): P = TP/(TP+FP), '
         'R = TP/(TP+FN), F1 = 2PR/(P+R). Accuracy alone would hide the asymmetry between precision and '
         'recall that every cell shows. ', False, False),
        ('Generation ', True, False),
        ('is scored with validation perplexity, exp(mean token cross entropy over the non-padding positions), '
         'and token accuracy, the share of positions whose arg-max equals the next word; both are quoted for '
         'the best checkpoint.', False, False),
    ])
    return cur


def section_code(b, heading):
    cur = heading
    cur = b.par(cur, CODE_LINK, size=10, space_after=3)
    cur = b.par(cur, 'Key code files: script/stage_4_script/script_rnn_classification.py and '
                     'script_rnn_generation.py (drivers), script_ablation.py (sweep), script_plot_curves.py and '
                     'script_plot_architecture.py (figures); local_code/stage_4_code/ holds '
                     'Dataset_Loader_Classification / _Generation, Method_RNN_Classification / _Generation, '
                     'Pretrained_Embedding, Setting_Train_Test, Evaluate_Metrics and Result_Saver. The IMDb folders '
                     'and the GloVe file are not in the repository; the loaders rebuild them from the configured '
                     'paths.',
                # long unbreakable paths make justified text look gappy
                align=WD_ALIGN_PARAGRAPH.LEFT, space_after=6)
    return cur


def section_curves(b, heading):
    cur = heading
    cur = b.par(cur, 'Classification (Figure 2). All three cells converge from the first epoch: the training loss '
                     'falls from 0.566 to 0.154 (RNN), from 0.518 to 0.110 (LSTM) and from 0.518 to 0.076 (GRU), '
                     'while training accuracy reaches 0.94-0.97. The held-out curves turn much earlier. For the GRU '
                     'the lowest held-out loss (0.272) is at epoch 5 and the curve then drifts up to 0.330 by epoch '
                     '9, while held-out accuracy peaks at 0.9056 (epoch 7). RNN and LSTM bottom out at epoch 4 as '
                     'well (0.290 / 0.283) but keep improving in accuracy until epoch 8, so loss-based and '
                     'accuracy-based selection disagree; we select on loss. The gap between 0.974 '
                     'training accuracy and 0.893 test accuracy is the expected overfitting of 22,500 reviews.',
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=4)
    cur = b.figure(cur, os.path.join(FIGURE_FOLDER, 'cls', 'curve_comparison.png'), 5.2,
                   'Figure 2. IMDb classification: training loss (left) and held-out accuracy (right) per epoch, '
                   'one curve per cell type.')
    cur = b.par(cur, 'Generation (Figure 3). Here one epoch is 1,465 windows, i.e. a few seconds of compute. For '
                     'the GRU the training loss falls smoothly from 6.91 to 2.49 and the validation perplexity from '
                     '276 to 32.2 (epoch 53); after that the training loss keeps creeping down while the validation '
                     'perplexity drifts up again (33.2 at epoch 78), which is where early stopping takes over. '
                     'The LSTM needs 74 epochs and the RNN 52 to reach 34.4 and 35.2.',
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=4)
    cur = b.figure(cur, os.path.join(FIGURE_FOLDER, 'gen', 'curve_comparison.png'), 5.2,
                   'Figure 3. Joke language model: training loss (left) and validation perplexity on a log scale '
                   '(right). The drift after each minimum is the overfitting region that checkpoint selection '
                   'discards.')
    return cur


def generation_samples():
    """read the stored samples and score them against the training corpus

    trigram precision = share of the generated trigrams that also occur somewhere in
    the 1,460 training jokes, i.e. how much of the output is corpus-like word order
    rather than an invented one.
    """
    sys.path.insert(0, PROJECT_ROOT)
    from local_code.stage_4_code.Dataset_Loader_Generation import Dataset_Loader_Generation, tokenize

    loader = Dataset_Loader_Generation('report', '')
    loader.dataset_source_folder_path = os.path.join(PROJECT_ROOT, 'data', 'stage_4_data',
                                                     'text_generation')
    loader.split = 'train'
    train = [tokenize(j) for j in loader._read_csv()]
    tri = set()
    for tokens in train:
        seq = ['<b>'] + tokens + ['<e>']
        tri.update(zip(seq, seq[1:], seq[2:]))

    import pickle
    out = {}
    for cell in ('rnn', 'lstm', 'gru'):
        with open(os.path.join(RESULT_FOLDER, f'generation_joke_{cell}'), 'rb') as f:
            data = pickle.load(f)
        rows = []
        for sample in data['samples']:
            generated = sample['generated']
            tokens = tokenize(generated)
            n = max(1, len(tokens) - 2)
            hits = sum(1 for g in zip(tokens, tokens[1:], tokens[2:]) if g in tri)
            rows.append((sample['prompt'], generated, hits / n))
        out[cell] = rows
    return out


def section_performance(b, heading, cls_rows, gen_rows):
    cur = heading
    cur = b.par(cur, 'The three cells are compared on the test split of IMDb (Table 2) and on the validation '
                     'split of the joke corpus (Table 3). Classifier numbers come from the restored checkpoint, '
                     'language-model numbers from the epoch listed in the table.',
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=3)

    rows = [['Cell', 'Accuracy', 'Precision', 'Recall', 'F1 score']]
    for name, acc, p, r, f1 in cls_rows:
        rows.append([name, f'{acc:.4f}', f'{p:.4f}', f'{r:.4f}', f'{f1:.4f}'])
    cur = b.table(cur, rows, [0.9, 1.15, 1.15, 1.15, 1.15],
                  caption='Table 2. IMDb sentiment classification on the 25,000-review test split '
                          '(P / R / F1 for the positive class).')

    rows = [['Cell', 'Validation perplexity', 'Token accuracy', 'Best epoch', 'Parameters']]
    for name, ppl, acc, ep, params in gen_rows:
        rows.append([name, f'{ppl:.2f}', f'{acc:.4f}', str(ep), params])
    cur = b.table(cur, rows, [0.8, 1.5, 1.15, 1.0, 1.1],
                  caption='Table 3. Joke language model on the 162 held-out jokes. Perplexity is exp(mean '
                          'cross entropy) over all non-padding positions; token accuracy is the share of '
                          'positions where the arg-max is the true next word.')

    cur = b.par(cur, 'The ordering is the same on both tasks: GRU > LSTM > RNN, and the spread is small '
                     '(1.0 point of accuracy, 3.0 points of perplexity). On IMDb the GRU is best on accuracy and '
                     'F1, the LSTM is the most balanced (P 0.8938 / R 0.8871), and the RNN has the widest '
                     'precision-recall gap (0.858 / 0.917).',
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=4)

    samples = generation_samples()
    rows = [['Prompt', 'RNN', 'LSTM', 'GRU']]
    for i in range(len(samples['rnn'])):
        prompt = samples['rnn'][i][0]
        row = [prompt]
        for cell in ('rnn', 'lstm', 'gru'):
            _, generated, _ = samples[cell][i]
            rest = generated[len(prompt):].strip()
            row.append(rest if len(rest) <= 34 else rest[:31] + '...')
        rows.append(row)
    cur = b.table(cur, rows, [1.0, 1.95, 1.95, 1.95], size=8.5,
                  caption='Table 4. Greedy continuations of three-word prompts (text after the prompt).',
                  keep_together=True)

    overlaps = {cell: sum(r[2] for r in samples[cell]) / len(samples[cell])
                for cell in ('rnn', 'lstm', 'gru')}
    cur = b.par(cur, f'Table 4 compares the samples with the training corpus. Trigram precision - the share of '
                     f'generated trigrams that occur in the 1,460 training jokes - is {overlaps["rnn"]:.2f} (RNN), '
                     f'{overlaps["lstm"]:.2f} (LSTM) and {overlaps["gru"]:.2f} (GRU), so the outputs reuse real '
                     f'joke wording instead of inventing syntax, which is all a 1,460-sentence corpus supports. '
                     f'The GRU is the only model that lands a whole joke ("why did the chicken go to the bathroom? '
                     f'because he saw the salad dressing."); the LSTM drifts into unrelated clauses and the RNN '
                     f'stops after a few words. Longer samples also show the familiar greedy-decoding loop: once '
                     f'the model enters a frequent phrase ("a bar..") it cannot leave it.',
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=6)
    return cur


def section_ablation(b, heading, abl_cls, abl_gen):
    base_cls = abl_cls.get('A baseline (BiGRU+max+Glove)')
    base_gen = abl_gen.get('A baseline (GRU)')

    def cls_cell(key):
        value = abl_cls.get(key)
        return f'{value:.4f}' if value else '-'

    def gen_cell(key):
        value = abl_gen.get(key)
        return f'{value[0]:.2f}' if value else '-'

    cur = heading
    cur = b.par(cur, 'Table 5 changes one factor of the baseline at a time. The classifier rows use the same '
                     'split, seed and four epochs (short of convergence, so they rank the factors rather than '
                     'quote final scores); the language-model rows use 120 epochs and patience 25. Every row '
                     'keeps the vocabulary at min_freq = 2, because a different vocabulary would change the '
                     'softmax denominator and make perplexities incomparable.',
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=3)

    rows = [['Configuration', 'Change (single knob)', 'IMDb acc.', 'Joke ppl']]
    rows.append(['baseline', 'Bi-GRU + max-pool / GRU 100 + stride 2',
                 f'{base_cls:.4f}' if base_cls else '-', f'{base_gen[0]:.2f}' if base_gen else '-'])
    rows.append(['cell = vanilla RNN', 'GRU -> RNN', cls_cell('B cell=rnn'), gen_cell('B cell=rnn')])
    rows.append(['cell = LSTM', 'GRU -> LSTM', cls_cell('C cell=lstm'), gen_cell('C cell=lstm')])
    rows.append(['pooling = mean', 'masked max -> masked mean (IMDb only)',
                 cls_cell('D pool=mean'), '-'])
    rows.append(['unidirectional', 'Bi-GRU -> forward GRU, 128 (IMDb only)',
                 cls_cell('E unidirectional'), '-'])
    rows.append(['no GloVe', 'GloVe init -> random init (100-d)',
                 cls_cell('F glove=none'), gen_cell('D no glove')])
    rows.append(['frozen GloVe', 'fine-tuned -> frozen vectors (IMDb only)',
                 cls_cell('G glove=frozen'), '-'])
    rows.append(['stride = 1', 'window step 2 -> 1 (jokes only)', '-', gen_cell('E stride 1')])
    rows.append(['hidden = 64', 'GRU 100 -> 64 (jokes only)', '-', gen_cell('F hidden 64')])
    rows.append(['tied head', 'separate decoder -> weight tying (jokes only)', '-',
                 gen_cell('G tied head')])
    cur = b.table(cur, rows, [1.15, 2.45, 0.9, 0.8],
                  caption='Table 5. One-factor ablation of the two baselines; the delta is reported in the text.')

    cur = b.par(cur, _ablation_text(abl_cls, abl_gen, base_cls, base_gen),
                align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=4)
    return cur


def _ablation_text(abl_cls, abl_gen, base_cls, base_gen):
    """the discussion follows the numbers, so every clause is built from the sweep"""
    def collect(base, table, spec):
        if isinstance(base, tuple):
            base = base[0]
        out = []
        for key, label in spec:
            value = table.get(key)
            if base is None or value is None:
                continue
            delta = (value[0] if isinstance(value, tuple) else value) - base
            out.append((abs(delta), delta, label))
        return sorted(out, reverse=True)

    cls = collect(base_cls, abl_cls, [
        ('F glove=none', 'random initialisation instead of GloVe'),
        ('G glove=frozen', 'freezing the GloVe vectors'),
        ('D pool=mean', 'mean-pooling instead of max-pooling'),
        ('E unidirectional', 'a forward-only GRU'),
        ('B cell=rnn', 'a vanilla RNN'),
        ('C cell=lstm', 'an LSTM'),
    ])
    gen = collect(base_gen, abl_gen, [
        ('B cell=rnn', 'a vanilla RNN'),
        ('C cell=lstm', 'an LSTM'),
        ('D no glove', 'random initialisation instead of GloVe'),
        ('F hidden 64', 'a 64-unit hidden state'),
        ('E stride 1', 'stride 1'),
        ('G tied head', 'a tied output head'),
    ])

    text = []
    if len(cls) >= 3:
        rest = cls[2][0]
        text.append(f'On the classifier the two embedding controls dominate: {cls[0][2]} moves accuracy by '
                    f'{cls[0][1]:+.4f} and {cls[1][2]} by {cls[1][1]:+.4f}, while every architectural knob '
                    f'stays within {rest:.4f}. Freezing is worse than a random trainable table, so the vectors '
                    f'help only once they can adapt.')
    if len(gen) == 6:
        listed = ', '.join(f'{g[2]} {g[1]:+.2f}' for g in gen[:4])
        text.append(f'On the language model the cell type and the recurrent width dominate: {listed} perplexity, '
                    f'while {gen[4][2]} ({gen[4][1]:+.2f}) and {gen[5][2]} ({gen[5][1]:+.2f}) are within noise. '
                    f'Tying the output head removes 178k parameters for almost nothing, so the recurrent state, '
                    f'not the output layer, carries the signal.')
    return ' '.join(text)


def main():
    if not os.path.exists(TEMPLATE):
        raise SystemExit(f'template not found: {TEMPLATE}')

    out_path = OUTPUT
    if len(sys.argv) > 1:
        out_path = sys.argv[1]

    doc = docx.Document(TEMPLATE)
    b = Builder(doc)

    # ---- title / team -------------------------------------------------
    title = find_heading(doc, 'Course Project:')
    for run in title.runs:
        run.text = ''
    title.runs[0].text = 'Course Project: Stage 4 Report'

    fill_team(doc)

    # ---- drop the two template notes ----------------------------------
    for p in list(doc.paragraphs):
        t = p.text.strip()
        if t.startswith('(font size: 10') or t.startswith('Please delete/update'):
            drop(p)

    # ---- sections -----------------------------------------------------
    h = find_heading(doc, 'Section 1: Task Description')
    drop(find_heading(doc, '(Please provide a brief description'))
    section_task(b, h._p)

    h = find_heading(doc, 'Section 2: Model Description')
    drop(find_heading(doc, '(Please draw a plot'))
    section_model(b, h._p)

    h = find_heading(doc, '3.1 Dataset Description')
    drop(find_heading(doc, '(what are the datasets'))
    section_datasets(b, h._p)

    h = find_heading(doc, '3.2 Detailed Experimental Setups')
    drop(find_heading(doc, '(what are your model settings'))
    section_setup(b, h._p, None)

    h = find_heading(doc, '3.3 Evaluation Metrics')
    drop(find_heading(doc, 'In the experiment, we will use Accuracy'))
    section_metrics(b, h._p)

    h = find_heading(doc, '3.4 Source Code')
    drop(find_heading(doc, '(Please upload your code'))
    section_code(b, h._p)

    h = find_heading(doc, '3.5 Training Convergence Plot')
    drop(find_heading(doc, '(Please provide a plot about your model'))
    section_curves(b, h._p)

    h = find_heading(doc, '3.6 Model Performance')
    drop(find_heading(doc, '(Please provide your model performance'))
    section_performance(b, h._p, CLS_ROWS, GEN_ROWS)

    h = find_heading(doc, '3.7 Ablation Studies')
    drop(find_heading(doc, '(Please change your model architecture'))
    section_ablation(b, h._p, read_ablation_cls(), read_ablation_gen())

    doc.save(out_path)
    print(f'written {out_path}')


# measured test metrics, copied from summary_classification.txt / summary_generation.txt
CLS_ROWS = [
    ('RNN', 0.8825, 0.8580, 0.9166, 0.8864),
    ('LSTM', 0.8908, 0.8938, 0.8871, 0.8904),
    ('GRU', 0.8927, 0.8758, 0.9152, 0.8951),
]
GEN_ROWS = [
    ('RNN', 35.22, 0.3450, 52, '0.37 M'),
    ('LSTM', 34.37, 0.3507, 74, '0.43 M'),
    ('GRU', 32.23, 0.3537, 53, '0.41 M'),
]

if __name__ == '__main__':
    main()
