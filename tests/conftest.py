"""Test session bootstrap.

xgboost decides once, at import time, whether scikit-learn is usable
(``xgboost.compat.SKLEARN_INSTALLED``). If that first import happens while
another test module is loading and the scikit-learn import fails transiently,
every later ``XGBClassifier()`` raises "sklearn needs to be installed". Importing
scikit-learn (then xgboost) here, before any test module is collected, makes the
detection deterministic. If the import really fails, the traceback is written to
``experiments/final/sklearn_import_error.txt`` for diagnosis.
"""

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import sklearn  # noqa: F401
    import sklearn.base  # noqa: F401
    import sklearn.model_selection  # noqa: F401
    import xgboost  # noqa: F401
    from xgboost import compat as _xgb_compat

    if not _xgb_compat.SKLEARN_INSTALLED:
        raise ImportError('xgboost.compat.SKLEARN_INSTALLED is False after import')
except Exception:  # pragma: no cover - diagnostic only
    target = ROOT / 'experiments' / 'final' / 'sklearn_import_error.txt'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f'python: {sys.executable}\nsys.path: {sys.path}\n\n' + traceback.format_exc(),
        encoding='utf-8',
    )
