import unittest
from .matrix_v1 import load


class MatrixTests(unittest.TestCase):
    def test_matrix(self):
        datasets=load()["datasets"]
        self.assertEqual({k:len(v["methods"]) for k,v in datasets.items()},
                         {"infiagent":14,"parrot":8,"statqa":6})
        stat={r["id"]:r["display"] for r in datasets["statqa"]["methods"]}
        self.assertEqual(stat["K"],"w/o Statistical Observations")
        self.assertEqual(stat["S"],"w/o Statistical Knowledge")
        self.assertEqual(stat["direct"],"w/o Both")
        for ds,d in datasets.items():
            names=[r["display"] for r in d["methods"]]
            self.assertEqual(names.count("FlowAgent"),1)
            self.assertEqual("w/o Local Recovery" in names,ds=="infiagent")
