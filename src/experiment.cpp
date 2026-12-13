#include "training.h"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace {
double number(const char* argument) {
    size_t end;
    const auto value = std::stod(argument, &end);
    if (argument[end] || !std::isfinite(value))
        throw std::invalid_argument("Expected a finite number");
    return value;
}
}

Experiment parse_arguments(Method method, Dataset dataset, int argc, char** argv) {
    Experiment run{method, dataset};
    const int expected = method == Method::msgd ? 2 : method == Method::easgd ? 3 : 4;
    if (argc != expected) {
        const auto args = method == Method::msgd ? "<delta>" :
                          method == Method::easgd ? "<tau> <alpha>" : "<tau> <alpha> <delta>";
        throw std::invalid_argument(std::string("Usage: ") + argv[0] + " " + args);
    }
    if (run.distributed()) {
        size_t end;
        run.tau = std::stoi(argv[1], &end);
        if (argv[1][end] || run.tau < 1)
            throw std::invalid_argument("tau must be a positive integer");
        run.alpha = number(argv[2]);
    }
    if (method != Method::easgd) {
        run.delta = number(argv[argc - 1]);
        if (run.delta < 0) throw std::invalid_argument("delta must be nonnegative");
    }
    return run;
}

std::string Experiment::result_path(int size, int rank) const {
    const auto data = dataset == Dataset::mnist ? "mnist" : "cifar";
    const auto folder = method == Method::msgd ? "msgd" : method == Method::easgd ? "easgd" : "eamsgd";
    std::ostringstream path;
    path << "../results/" << data << "/" << folder << "/stats_" << data;
    if (distributed()) {
        path << (method == Method::easgd ? "_EASGD" : "_EAMSGD")
             << "_size" << size << "_rank_" << rank << "_tau_" << tau << "_alpha_" << alpha;
        if (method == Method::eamsgd) path << "_delta_" << delta << "_momentum_0";
    } else {
        path << "_MSGD_delta_" << delta;
    }
    return path.str() + ".txt";
}

const char* Experiment::header(int rank) const {
    if (!distributed()) return "Duration,Accuracy,Sample_Mean_Loss,Test_Accuracy,Test_Mean_loss";
    if (rank == 0) return "Duration,Accuracy,Sample_Mean_Loss,Testing_accuracy,Testing_Mean_Loss";
    return method == Method::easgd ? "Duration,Accuracy,Sample_Mean_loss" :
                                     "Duration,Accuracy,Sample_Mean_loss,Total_comm_time";
}
