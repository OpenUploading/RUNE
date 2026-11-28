# LibriBrain100 upstream code

`libribrain100/constants.py` and `manifest.py` are unchanged files from
[neural-processing-lab/pnpl](https://github.com/neural-processing-lab/pnpl/tree/33aff3fd70a197a47f73a06cb5d1e6b0e1cbfb9b/pnpl/datasets/libribrain100),
commit `33aff3fd70a197a47f73a06cb5d1e6b0e1cbfb9b`. The local `__init__.py`
only exposes the package without importing the rest of PNPL.

RUNE uses this official inventory to choose Subject 0 recordings and their source
repositories. The small preparation wrapper pins dataset revisions and adds the
published broad-training subset and MEG-XL sensor/model inputs. The MEG-XL
word-window loader retains the paper's event-level partitions and preprocessing;
PNPL's session-level partition labels do not replace those rules.
