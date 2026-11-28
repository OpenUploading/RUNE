"""MEG2text: word classification from MEG recordings on LibriBrain100.

The package provides reusable metrics, readouts and result verification:

* :mod:`meg2text.metrics`  - the benchmark metric (per-corpus Top-k balanced
  accuracy and its equal-weight four-corpus mean);
* :mod:`meg2text.readout`  - a reference implementation of the class-balanced
  linear readout (E3) and of the frozen-T5 score fusion (E14/E15);
* :mod:`meg2text.results`  - the registry of archived TEST results and the
  code that recomputes every reported number from them (standard library only);
* :mod:`meg2text.cli`      - the ``rune`` command-line interface.

Submodules that need NumPy import it lazily, so ``meg2text.results`` and
``rune verify`` run on a bare Python installation.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
