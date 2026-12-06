# Short FIH demos

## Ask a local model

With Ollama running and Qwen3.5 4B installed, run:

```sh
fih ask --model qwen3.5:4b --reasoning off "Return only the result of 19 + 23."
```

The intended response is `42`. Use this as a basic inference check.

## Verify an integral end to end

From the FIH repository, install the optional scientific dependencies and run
the bundled example:

```sh
python -m pip install '.[science]'
fih math verify fih/examples/workflows/math-integral.json
```

FIH computes the integral symbolically, checks it independently by quadrature,
and records the result and inputs in its managed experiment directory. The
expected value is about `8.389056099`. This workflow runs without a model.
