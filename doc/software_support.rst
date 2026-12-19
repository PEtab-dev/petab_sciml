.. _software_support:

Software support
================

The following tools import PEtab SciML problems for simulation and training:

- `AMICI <https://github.com/AMICI-dev/AMICI>`__
  (`Example <https://amici.readthedocs.io/en/latest/examples/example_petab_sciml/ExamplePEtabSciML.html>`__)
- `PEtab.jl <https://github.com/sebapersson/PEtab.jl>`__
  (`Example <https://sebapersson.github.io/PEtab.jl/stable/tutorials/sciml/standard_format>`__)
- `PEtab.de <https://petab.de/docs/opening/#petab-sciml>`__ runs small
  problems in the browser using sbmlsim-core compiled to WebAssembly.
  `Fit a neural network coupled to an SBML decay model <https://petab.de/?example=sciml_decay>`__
  and download the fitted weights as HDF5.
- `sbmlsim <https://matthiaskoenig.github.io/sbmlsim/petab_sciml/>`__
  provides Python tools to create, edit, fit, and export PEtab SciML problems.
  Its Rust engine,
  `sbmlsim-core <https://matthiaskoenig.github.io/sbmlsim-core/petab_sciml/>`__,
  can also be used directly from Python. It supports networks that set initial
  values, enter the ODE dynamics, or predict observables.

If your tool supports PEtab SciML and you would like it listed here, please
`open an issue <https://github.com/PEtab-dev/petab_sciml/issues>`__.

Support for neural network layers and activation functions varies by tool.
See the :ref:`Neural network YAML format <layers_activation>` page for AMICI
and PEtab.jl, and the
`sbmlsim-core layer guide <https://matthiaskoenig.github.io/sbmlsim-core/petab_sciml/#hybrid-layers-and-limits>`__
for sbmlsim and PEtab.de.
