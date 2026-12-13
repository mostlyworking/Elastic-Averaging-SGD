#include "training.h"
#include "cifar10.h"
#include "convnet.h"
#include "elastic.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
using Clock = std::chrono::steady_clock;

struct Metrics {
    double loss = 0;
    int64_t correct = 0;
    int64_t samples = 0;

    torch::Tensor observe(ConvNet& model, const torch::data::Example<>& batch) {
        auto output = model->forward(batch.data);
        auto error = torch::nn::functional::cross_entropy(output, batch.target);
        samples += batch.data.size(0);
        loss += error.item<double>() * batch.data.size(0);
        correct += output.argmax(1).eq(batch.target).sum().item<int64_t>();
        return error;
    }

    double accuracy() const { return static_cast<double>(correct) / samples; }
    double mean_loss() const { return loss / samples; }
};

template<class Loader>
Metrics evaluate(ConvNet& model, Loader& loader) {
    torch::InferenceMode guard;
    model->eval();
    Metrics metrics;
    for (const auto& batch : loader) metrics.observe(model, batch);
    return metrics;
}

template<class MakeDataset>
void run_epochs(const Experiment& run, int size, int rank, MakeDataset dataset) {
    const auto start = Clock::now();
    auto training = torch::data::make_data_loader(dataset(true), run.batch_size());
    auto testing = rank == 0 ? torch::data::make_data_loader(dataset(false), run.batch_size()) : nullptr;
    const bool cifar = run.dataset == Dataset::cifar;
    ConvNet model(10, cifar ? 3 : 1, cifar ? 32 : 28);
    TrainingStep update(run, size, rank, model->parameters());

    const std::filesystem::path path = run.result_path(size, rank);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::app);
    if (!file) throw std::runtime_error("Cannot open " + path.string());
    file.exceptions(std::ios::badbit | std::ios::failbit);
    if (std::filesystem::file_size(path) == 0) file << run.header(rank) << '\n';

    for (int epoch = 1; epoch <= run.epochs(); ++epoch) {
        model->train();
        Metrics metrics;
        for (const auto& batch : *training) {
            torch::AutoGradMode gradients(!update.is_center());
            update.apply(metrics.observe(model, batch));
        }

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
        file << elapsed.count() << ',' << metrics.accuracy() << ',' << metrics.mean_loss();
        std::cout << "Rank " << rank << " epoch " << epoch << "/" << run.epochs()
                  << " loss " << metrics.mean_loss() << " accuracy " << metrics.accuracy();
        if (testing) {
            const auto test = evaluate(model, *testing);
            file << ',' << test.accuracy() << ',' << test.mean_loss();
            std::cout << " test loss " << test.mean_loss() << " test accuracy " << test.accuracy();
        } else if (run.method == Method::eamsgd) {
            file << ',' << update.communication_seconds();
        }
        file << std::endl;
        std::cout << std::endl;
    }
}
}

void train(const Experiment& run, int size, int rank) {
    using namespace torch::data::transforms;
    using torch::data::datasets::MNIST;
    if (run.dataset == Dataset::mnist) {
        run_epochs(run, size, rank, [](bool training) {
            return MNIST("../dataset/mnist/", training ? MNIST::Mode::kTrain : MNIST::Mode::kTest)
                .map(Normalize<>(0.1307, 0.3081)).map(Stack<>());
        });
    } else {
        run_epochs(run, size, rank, [](bool training) {
            return CIFAR10("../dataset/cifar-10-batches-bin", training ? CIFAR10::Mode::kTrain : CIFAR10::Mode::kTest)
                .map(Normalize<>({0.4914, 0.4822, 0.4465}, {0.2023, 0.1994, 0.2010}))
                .map(Stack<>());
        });
    }
}
