#include "cifar10.h"
#include "convnet.h"
#include "elastic.h"
#include "training.h"

#include <filesystem>
#include <fstream>
#include <mpi.h>

void check_exchange(int rank) {
    auto weight = torch::tensor({rank ? 6.f : 2.f}, torch::requires_grad());
    Experiment run{Method::eamsgd, Dataset::mnist, 2, 0.25, 0.5};
    TrainingStep update(run, 2, rank, {weight});
    // First exchange gives 3 and 5. Worker updates are -0.2 and -0.3.
    update.apply((weight * 20).sum());
    update.apply((weight * 20).sum());
    TORCH_CHECK(torch::allclose(weight, torch::tensor({rank ? 4.5f : 3.f})));
}

void check_data() {
    namespace fs = std::filesystem;
    const auto directory = fs::path("cifar-test-fixture");
    TORCH_CHECK(fs::create_directory(directory));
    auto path = directory / "test_batch.bin";
    {
        std::ofstream output(path, std::ios::binary);
        output.put(7).put(static_cast<char>(255));
        output.seekp(10000 * 3073 - 1);
        output.put(0);
    }
    CIFAR10 data(directory.string(), CIFAR10::Mode::kTest);
    TORCH_CHECK(data.size().value() == 10000 && !data.is_train());
    TORCH_CHECK(data.get(0).target.item<int>() == 7);
    TORCH_CHECK(data.get(0).data.sum().item<float>() == 1);
    fs::resize_file(path, 1);
    bool rejected = false;
    try {
        CIFAR10 invalid(directory.string(), CIFAR10::Mode::kTest);
    } catch (const c10::Error&) {
        rejected = true;
    }
    fs::remove(path);
    fs::remove(directory);
    TORCH_CHECK(rejected);
}

int main(int argc, char** argv) {
    if (argc > 1) {
        MPI_Init(&argc, &argv);
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        check_exchange(rank);
        MPI_Finalize();
        return 0;
    }
    check_data();
    for (int channels : {1, 3}) {
        int side = channels == 1 ? 28 : 32;
        ConvNet model(10, channels, side);
        auto output = model->forward(torch::randn({2, channels, side, side}));
        TORCH_CHECK(output.size(0) == 2 && output.size(1) == 10);
        output.sum().backward();
        for (auto& parameter : model->parameters()) TORCH_CHECK(parameter.grad().defined());
    }
    Experiment run{Method::eamsgd, Dataset::mnist, 2, 0.25, 0.9};
    TORCH_CHECK(run.result_path(3, 1) ==
        "../results/mnist/eamsgd/stats_mnist_EAMSGD_size3_rank_1_tau_2_alpha_0.25_delta_0.9_momentum_0.txt");
}
