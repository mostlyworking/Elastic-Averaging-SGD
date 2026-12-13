# Elastic Averaging SGD

This project compares momentum SGD (MSGD), elastic averaging SGD (EASGD), and elastic averaging momentum SGD (EAMSGD) on MNIST and CIFAR-10. It uses LibTorch for CPU training and MPI for communication between processes.

Dan Vicente and Erik Lindé wrote the original project for KTH course SF2568 in spring 2024. The CIFAR-10 reader is adapted from [Lei Mao’s implementation](https://github.com/leimao/LibTorch-ResNet-CIFAR). The algorithms are based on [Deep Learning with Elastic Averaging SGD](https://arxiv.org/abs/1412.6651).

## Build and test

Install CMake 3.16 or later, a C++17 compiler, MPI with C++ support, and LibTorch. From the repository root, run

```bash
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/usr/local/libtorch
cmake --build build --parallel
(cd build && ctest --output-on-failure)
```

Change the prefix to match your LibTorch installation. Tests use synthetic inputs and launch two local MPI processes. They require no downloaded datasets.

## Train

The repository includes MNIST. For CIFAR-10, extract the [binary distribution](https://www.cs.toronto.edu/~kriz/cifar.html) into `dataset/cifar-10-batches-bin/` so it contains `data_batch_1.bin` through `data_batch_5.bin` and `test_batch.bin`.

Run from `src/` so relative dataset and result paths resolve correctly. Replace the `_mnist` suffix with `_cifar` for CIFAR-10.

```bash
cd src
./msgd_mnist 0.9
mpiexec -n 5 ./easgd_mnist 4 0.25
mpiexec -n 5 ./eamsgd_mnist 2 0.25 0.9
```

| Method | Arguments in order | Processes |
| --- | --- | --- |
| MSGD | delta | One |
| EASGD | tau, alpha | One center plus one or more workers |
| EAMSGD | tau, alpha, delta | One center plus one or more workers |

- **tau** is the number of batches between exchanges, starting at batch zero.
- **alpha** is the fraction of the distance each process moves toward its peer during an exchange.
- **delta** is the momentum coefficient. Zero disables momentum.

Each worker computes gradients at its current weights. On exchange steps, rank zero exchanges parameters with workers in rank order. Workers then apply the local optimizer step. EAMSGD uses LibTorch momentum buffers so the elastic correction stays separate from gradient history. This corrects the former temporary tensor assignments and may change results compared with archived runs.

The learning rate is 0.01. MNIST runs for 10 epochs and CIFAR-10 for 15. Batch size is 1000 except for MNIST EASGD, which uses 100.

## Results and experiments

Each run **appends** CSV rows to `results/<dataset>/<method>/`, including existing files for matching settings. Duration is cumulative milliseconds. EAMSGD workers also record cumulative communication time in seconds. Rank zero records test metrics.

The Bash scripts in `src/experiment*.sh` run MNIST parameter sweeps. Review the process counts and grid before running them. A full sweep can take days.

## Code layout

- `src/main.cpp` handles startup, MPI lifetime, and failures.
- `src/experiment.cpp` parses arguments and preserves the historical filenames and CSV headers.
- `src/training.cpp` contains data preparation, training, and evaluation.
- `src/elastic.cpp` handles optimizer steps and MPI parameter exchange.
- `src/ConvNet.cpp` defines the shared CNN. Input dimensions determine the first linear layer’s size.
- `src/cifar10.cpp` reads binary CIFAR-10 records.
- `tests/training_test.cpp` checks the data reader, models, result naming, and MPI updates.
