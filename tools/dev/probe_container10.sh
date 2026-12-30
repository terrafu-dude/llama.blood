#!/usr/bin/env bash
# Probe 10: python venv + numpy/gguf install, and what gguf.quants offers.
set -euo pipefail
# No python3-venv in the image and HOME is not writable; install into the repo mount instead.
python3 -m pip install -q --target=/work/.pylibs --break-system-packages numpy==2.3.5 gguf==0.19.0
export PYTHONPATH=/work/.pylibs
echo "==installed=="; python3 -c "import numpy, gguf; print(numpy.__version__, 'gguf-ok')"
echo "==quants names=="; python3 - <<'EOF'
import gguf.quants as q
print([n for n in dir(q) if not n.startswith('_')])
import inspect
try:
    print(inspect.signature(q.dequantize))
except Exception as e:
    print("dequantize sig:", e)
if hasattr(q, 'quantize'):
    print(inspect.signature(q.quantize))
    print(q.quantize.__doc__)
EOF
echo "==types covered=="; python3 - <<'EOF'
from gguf.quants import dequantize
import numpy as np
# probe which types dequantize handles by name if there is a table
import gguf.quants as q
src = inspect = None
import inspect as i2
txt = i2.getsource(q)
import re
print(sorted(set(re.findall(r"GGUFQuantType\.(\w+)", txt)))[:40])
EOF