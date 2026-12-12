.. _math:

Mathematical Foundations
========================

This chapter explains the ideas behind magli's models and numerical methods.
Each section begins with the problem an ingredient solves before introducing
its equations.

.. tip::

   For a more guided introduction, use the
   `interactive learning dashboard <dashboard/index.html>`_. Its foundations
   track assumes no prior regression or linear algebra, then branches into
   separate Eilers & Marx and Wood lessons.

Reading paths
-------------

* **New to GAMs?** Start with :doc:`math/foundations`. It explains additive
  predictions, penalties, effective degrees of freedom, uncertainty, and
  diagnostics using shared concepts.
* **Using uniform B-splines and grid search?** Continue with
  :doc:`math/eilers` for the Eilers-Marx basis, difference penalties, SVD
  solver, and GCV workflow.
* **Using automatic REML or GCV optimization?** Continue with
  :doc:`math/wood` for Wood's basis families, identifiability constraints,
  numerical solver, smoothing optimization, and inference.

The chapters are references rather than a single required sequence. Use the
section links below to jump to a particular method.

.. toctree::
   :maxdepth: 2

   math/foundations
   math/eilers
   math/wood

Chapter guide
-------------

* :doc:`math/foundations` introduces additive models and the shared ideas
  needed to read fitted curves and diagnostics.
* :doc:`math/eilers` covers uniform B-splines, discrete difference penalties,
  the data-augmented SVD solver, GCV grid search, and observation weights.
* :doc:`math/wood` covers basis families, null-space constraint absorption,
  sum-to-zero identifiability, continuous REML/GCV optimization, and
  approximate F-tests.

Runnable companions
-------------------

Each backend chapter has an executed, self-checking notebook that follows the
same order as the text:

* :ref:`Eilers & Marx <part-eilers>`: `examples/eilers_backend_math_tutorial.ipynb`_
* :ref:`Wood <part-wood>`: `examples/wood_backend_math_tutorial.ipynb`_

The notebooks recompute the chapter identities numerically and finish with a
pass/fail audit of the main checks.

.. _examples/eilers_backend_math_tutorial.ipynb: https://github.com/dacts23/magli/blob/main/examples/eilers_backend_math_tutorial.ipynb
.. _examples/wood_backend_math_tutorial.ipynb: https://github.com/dacts23/magli/blob/main/examples/wood_backend_math_tutorial.ipynb
