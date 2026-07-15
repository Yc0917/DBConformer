# DBConformer BNCI2014001 Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the three DBConformer entry points import and use the local BNCI2014001/BCI IV 2a data without requiring missing baseline-model modules.

**Architecture:** Keep the existing DBConformer model and data pipeline unchanged. Remove only the three imports whose files are absent, and change the default dataset list in CO, CV, and LOSO to `BNCI2014001`. Validate imports, dataset preprocessing, and a small CPU forward pass in the existing `YC` environment.

**Tech Stack:** Python 3.9, Conda environment `YC`, PyTorch, NumPy, unittest.

---

### Task 1: Add a focused runtime regression test

**Files:**
- Create: `tests/test_dbconformer_runtime.py`

- [ ] **Step 1: Write the failing test**

Create a unittest module that verifies the missing-import regression, the three default dataset assignments, and the DBConformer data/model smoke path. The test should import `utils.network`, import all three entrypoints, parse their `data_name_list` assignments, load `BNCI2014001`, and run a two-sample forward pass.

- [ ] **Step 2: Run the test to verify it fails for the current reason**

Run:

```bash
cd /home/qss/amax/YC/DBConformer
conda run -n YC python -m unittest tests.test_dbconformer_runtime -v
```

Expected: the import test fails with `ModuleNotFoundError` for `models.ShallowConvNet_V2` before the implementation change.

### Task 2: Remove missing baseline imports and select BNCI2014001

**Files:**
- Modify: `utils/network.py:16,24,28`
- Modify: `utils/utils.py:19,22,667,768`
- Modify: `DBConformer_CO.py:129`
- Modify: `DBConformer_CV.py:128`
- Modify: `DBConformer_LOSO.py:118`

- [ ] **Step 1: Remove only the unavailable imports**

Delete these lines from `utils/network.py`:

```python
from models.ShallowConvNet_V2 import ShallowConvNetV2
from models.DBConformer_V2 import DBConformerV2
from models.IFMambaNet import IFMambaNet
```

Also remove the top-level `learn2learn` imports from `utils/utils.py` and place those two imports inside the existing `if 'MAML' in args.method:` blocks in `data_loader` and `data_loader_within`.

- [ ] **Step 2: Change all three default dataset lists**

Set each assignment to:

```python
data_name_list = ['BNCI2014001']
```

- [ ] **Step 3: Run the focused test to verify it passes**

Run:

```bash
conda run -n YC python -m unittest tests.test_dbconformer_runtime -v
```

Expected: all runtime tests pass. A deprecation warning from `timm.models.layers` is acceptable if it does not cause a test failure.

### Task 3: Verify repository state and preserve the large dataset boundary

**Files:**
- Verify: `data/BNCI2014001/X.npy`
- Verify: `git status`

- [ ] **Step 1: Confirm only intended source changes are present**

Run:

```bash
git diff --check
git status --short
```

Expected: source changes are limited to `utils/network.py`, `utils/utils.py`, and the three entry points; `data/BNCI2014001/X.npy` remains untracked and is not staged.

- [ ] **Step 2: Run independent import and data smoke checks**

Run:

```bash
conda run -n YC python -c "import utils.network, DBConformer_CO, DBConformer_CV, DBConformer_LOSO; print('imports: OK')"
conda run -n YC python -c "import numpy as np; x=np.load('data/BNCI2014001/X.npy', mmap_mode='r'); y=np.load('data/BNCI2014001/labels.npy', mmap_mode='r'); print(x.shape, y.shape)"
```

Expected: imports print `imports: OK`, and data prints `(5184, 22, 1001) (5184,)`.

- [ ] **Step 3: Review the final diff before any commit**

Run:

```bash
git diff -- utils/network.py DBConformer_CO.py DBConformer_CV.py DBConformer_LOSO.py
```

Expected: the three unavailable imports and top-level optional `learn2learn` imports are removed, the MAML imports are localized, and the three dataset lists are changed.
