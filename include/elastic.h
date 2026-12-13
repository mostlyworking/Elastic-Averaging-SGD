#pragma once

#include "training.h"
#include <torch/torch.h>

class TrainingStep {
public:
    TrainingStep(Experiment run, int size, int rank, std::vector<torch::Tensor> parameters);
    bool is_center() const { return run_.distributed() && rank_ == 0; }
    double communication_seconds() const { return communication_; }
    void apply(const torch::Tensor& loss);

private:
    Experiment run_;
    int size_;
    int rank_;
    std::vector<torch::Tensor> parameters_;
    torch::optim::SGD optimizer_;
    int step_ = 0;
    double communication_ = 0;
};
