# JIT checkpoint metadata Host regression

Run from the repository root with CPU PyTorch and NumPy installed:

```bash
python3 cannbot-skills/ops/pypto-precision-compare/precision-verify/tests/test_jit_checkpoint_metadata_path.py
```

The regression loads real `.data`/`.csv` files through the production helper,
and runs the complete precision CLI against real `torch.save` golden files.
It covers `.data` in directory and checkpoint names, multiple occurrences,
ordinary paths, six dtypes, tensor shape/value preservation, unrelated decoy
metadata and missing adjacent metadata. CSV lookup replaces only the final
file extension; directories and the checkpoint stem remain intact.

This tests Host file lookup and comparison orchestration. It does not run
PyPTO/CANN compilation, NPU kernels or device accuracy tests.
