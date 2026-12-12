Installation
============

.. code-block:: bash

   pip install "wave-delineator[plot] @ git+https://github.com/umr-lops/wave-delineator.git"

Dependencies: numpy, scipy, scikit-image; matplotlib for :mod:`wave_delineator.plot`
(extra ``plot``).

Development
-----------

.. code-block:: bash

   git clone https://github.com/umr-lops/wave-delineator.git
   cd wave-delineator
   pip install -e ".[dev,docs]"
   pre-commit install
   pytest --cov=wave_delineator
   sphinx-build -W -n docs docs/_build/html
