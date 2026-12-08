"""The BLAS thread count of the test suite.

OpenBLAS starts one thread per CPU in every process that imports NumPy, so
the ``-n logical`` workers, and the example and figure subprocesses they
spawn, each ask for every core at once. When the cores are taken, a small
``numpy.linalg.solve`` loop runs over a hundred times slower than on one
thread (measured on the two coupled-mode scattering benchmarks, one process
beside another job's load: 492 s against 3.6 s). This module sets
``OPENBLAS_NUM_THREADS=1`` before the workers start, so each inherits it;
an exported value is kept. It changes only the last bits of a large matrix
product (docs/guide/reproducibility.md), and no engine binary links BLAS.
pytest has imported NumPy before any conftest loads, so a ``-n 0`` run's
own process keeps its threads and only its subprocesses inherit the value;
export the variable for a single-process run on a busy machine.

It sits at the repository root so that it runs before the workers start,
whichever path the command names. The fixtures and the collection rules are
in ``uacpy/tests/conftest.py``.
"""
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
