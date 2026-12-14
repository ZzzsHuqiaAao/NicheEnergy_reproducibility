# Environments

Install NicheEnergy in a Python 3.10 environment:

```bash
pip install nicheenergy
```

For GPU setup, see the [installation guide](https://github.com/ZzzsHuqiaAao/NicheEnergy/blob/main/nicheenergy/INSTALL.md).
The optional `install_model_environment.sh NEW_VENV [PYTHON3.10]` creates a separate
CPU environment and installs the PyPI package.

Use `module/metrics/install_cpu_environment.sh` for a separate scoring environment.
Notebook table/figure replay needs NumPy, pandas, matplotlib and Jupyter; it does not
need the model or GPU. Comparator methods use their original dedicated environments;
`comparator_observed_versions.json` lists the observed versions.

`model-runtime.txt`, `model-constraints.txt` and `model_observed_versions.json` record
the historical model environment. `model-cpu-lock.txt` is retained for the separate
scoring installer; these older pins are not required for `pip install nicheenergy`.
