import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


class DBConformerRuntimeTest(unittest.TestCase):
    def test_network_and_entrypoints_import(self):
        from utils.network import backbone_net_dbconformer
        import DBConformer_CO
        import DBConformer_CV
        import DBConformer_LOSO

        self.assertTrue(callable(backbone_net_dbconformer))
        self.assertIsNotNone(DBConformer_CO)
        self.assertIsNotNone(DBConformer_CV)
        self.assertIsNotNone(DBConformer_LOSO)

    def test_entrypoints_default_to_bnci2014001(self):
        for filename in ('DBConformer_CO.py', 'DBConformer_CV.py', 'DBConformer_LOSO.py'):
            tree = ast.parse((ROOT / filename).read_text())
            assignments = [
                node.value
                for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == 'data_name_list'
                        for target in node.targets)
            ]
            self.assertTrue(assignments, filename)
            self.assertEqual(ast.literal_eval(assignments[-1]), ['BNCI2014001'])

    def test_bnci_data_and_dbconformer_forward(self):
        from models.DBConformer import DBConformer
        from utils.dataloader import data_process

        args = SimpleNamespace(backbone='DBConformer')
        X, y, subjects, paradigm, sample_rate, channels = data_process(args, 'BNCI2014001')
        self.assertEqual(X.shape, (1296, 22, 1001))
        self.assertEqual(y.shape, (1296,))
        self.assertEqual((subjects, paradigm, sample_rate, channels), (9, 'MI', 250, 22))

        model_args = SimpleNamespace(
            data_name='BNCI2014001', chn=22, time_sample_num=1001,
            class_num=2, patch_size=125, spa_dim=16,
            gate_flag=False, posemb_flag=True, branch='all', chn_atten_flag=True,
        )
        model = DBConformer(model_args, emb_size=40, tem_depth=2, chn_depth=2, n_classes=2)
        model.eval()
        with torch.no_grad():
            _, logits = model(torch.from_numpy(np.asarray(X[:2]).copy()).float().unsqueeze(1))
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertTrue(torch.isfinite(logits).all().item())


if __name__ == '__main__':
    unittest.main()
