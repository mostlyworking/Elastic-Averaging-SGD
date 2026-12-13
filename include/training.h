#pragma once

#include <string>

enum class Method { msgd, easgd, eamsgd };
enum class Dataset { mnist, cifar };

struct Experiment {
    Method method;
    Dataset dataset;
    int tau = 1;
    double alpha = 0;
    double delta = 0;

    bool distributed() const { return method != Method::msgd; }
    int epochs() const { return dataset == Dataset::mnist ? 10 : 15; }
    int batch_size() const {
        return dataset == Dataset::mnist && method == Method::easgd ? 100 : 1000;
    }
    std::string result_path(int size, int rank) const;
    const char* header(int rank) const;
};

Experiment parse_arguments(Method method, Dataset dataset, int argc, char** argv);
void train(const Experiment& experiment, int size, int rank);
