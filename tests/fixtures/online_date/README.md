# online_date test fixtures

Fabricated only (Gaussian class centres, 8 intents, 48 features); no archive data, no text, no model tensors. `tiny_corpus.npz` and `tiny_expected.json` were produced by `lab.online_date.dev.fabricate(0.4, n_intents=8, per=6, d=48, test_per=5, blocks=2)` and `run_block(1, ...)` at the commit that froze the code; the regression test in `tests/unit/test_online_date_fixtures.py` reruns block 1 from the stored corpus and compares counts exactly.
