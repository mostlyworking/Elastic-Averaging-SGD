#include "elastic.h"

#include <chrono>
#include <climits>
#include <mpi.h>

namespace {
using Clock = std::chrono::steady_clock;

void exchange_parameters(const std::vector<torch::Tensor>& parameters, int peer, double alpha) {
    torch::NoGradGuard guard;
    for (const auto& local : parameters) {
        TORCH_CHECK(local.is_cpu() && local.is_contiguous() && local.numel() <= INT_MAX,
                    "Expected contiguous CPU parameters within MPI count limits");
        auto remote = torch::empty_like(local);
        const auto count = static_cast<int>(local.numel());
        MPI_Sendrecv(local.data_ptr<float>(), count, MPI_FLOAT, peer, 0,
                     remote.data_ptr<float>(), count, MPI_FLOAT, peer, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        local.add_(remote.sub_(local), alpha);
    }
}

}

TrainingStep::TrainingStep(Experiment run, int size, int rank, std::vector<torch::Tensor> parameters)
    : run_(run), size_(size), rank_(rank), parameters_(std::move(parameters)),
      optimizer_(parameters_, torch::optim::SGDOptions(0.01).momentum(run.delta)) {}

void TrainingStep::apply(const torch::Tensor& loss) {
    if (!is_center()) {
        optimizer_.zero_grad();
        loss.backward();
    }

    // Exchange pre-step weights. The center incorporates workers in rank order.
    if (run_.distributed() && step_ % run_.tau == 0) {
        if (is_center()) {
            for (int peer = 1; peer < size_; ++peer)
                exchange_parameters(parameters_, peer, run_.alpha);
        } else {
            const auto before = Clock::now();
            exchange_parameters(parameters_, 0, run_.alpha);
            communication_ += std::chrono::duration<double>(Clock::now() - before).count();
        }
    }
    // Momentum tracks only local gradients, excluding the elastic correction.
    if (!is_center()) optimizer_.step();
    ++step_;
}
