import unittest
import numpy as np
from src.data import load_data, split_data, COLUMNS
from src.pipeline import ROOT, metrics


class PipelineTests(unittest.TestCase):
    def test_split_integrity(self):
        frame, _ = load_data(ROOT)
        splits = split_data(frame)
        groups = [set(part.index) for part in splits.values()]
        self.assertEqual(set.union(*groups), set(frame.index))
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(groups[i] & groups[j])
        for key, part in splits.items():
            self.assertEqual(set(part['class']), {0, 1})
            self.assertEqual(list(part.index), list(split_data(frame)[key].index))
        self.assertFalse(frame.duplicated(COLUMNS[:-1]).any())

    def test_metrics(self):
        result = metrics(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]))
        self.assertEqual(result['f1'], 1.0)
        self.assertEqual(result['roc_auc'], 1.0)


if __name__ == '__main__':
    unittest.main()
