"""The ceiling waiver is narrow: it cannot relax any other gate criterion."""
from pathlib import Path
import tempfile
import unittest
from scripts.run_t9 import ceiling_override


def gate(eligible=False,ceiling=False,kstar=0.05,smoke=False):
    return {'base_cert_eligible':eligible,'ceiling_condition':ceiling,
            'Kstar_minus_G_pp':kstar,'smoke_only':smoke}


class CeilingOverrideTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.doc=Path(self.tmp.name)/'decision.md';self.doc.write_text('# decision\n',encoding='utf-8')

    def tearDown(self):
        self.tmp.cleanup()

    def test_absent_document_returns_none(self):
        self.assertIsNone(ceiling_override(gate(),''))

    def test_sole_ceiling_failure_is_waived_with_digest(self):
        record=ceiling_override(gate(),str(self.doc))
        self.assertEqual(record['decision_doc'],str(self.doc))
        self.assertEqual(len(record['decision_doc_sha256']),64)
        self.assertEqual(record['Kstar_minus_G_pp'],0.05)

    def test_missing_document_file_raises(self):
        with self.assertRaises(ValueError):
            ceiling_override(gate(),str(Path(self.tmp.name)/'absent.md'))

    def test_constant_criterion_failure_is_not_waivable(self):
        with self.assertRaises(ValueError):
            ceiling_override(gate(kstar=0.2),str(self.doc))

    def test_other_failure_reason_is_not_waivable(self):
        # Eligible is False but the ceiling criterion did not fail: the refusal stands.
        with self.assertRaises(ValueError):
            ceiling_override(gate(ceiling=True),str(self.doc))

    def test_passed_gate_needs_no_waiver(self):
        with self.assertRaises(ValueError):
            ceiling_override(gate(eligible=True,ceiling=True,kstar=0.0),str(self.doc))
        self.assertIsNone(ceiling_override(gate(eligible=True,ceiling=True,kstar=0.0),''))

    def test_baseline_kstar_boundary(self):
        self.assertIsNotNone(ceiling_override(gate(kstar=0.10),str(self.doc)))
        with self.assertRaises(ValueError):
            ceiling_override(gate(kstar=0.1000001),str(self.doc))


if __name__=='__main__':unittest.main()
