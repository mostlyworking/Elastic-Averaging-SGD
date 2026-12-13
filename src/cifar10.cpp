// Adapted from https://github.com/leimao/LibTorch-ResNet-CIFAR/blob/main/src/cifar10.cpp
#include "cifar10.h"

#include <filesystem>
#include <fstream>

namespace {
constexpr int samples = 10000;
constexpr int pixels = 3 * 32 * 32;
constexpr int train_batches = 5;
}

CIFAR10::CIFAR10(const std::string& root, Mode mode) {
    const int batches = mode == Mode::kTrain ? train_batches : 1;
    images_ = torch::empty({batches * samples, 3, 32, 32}, torch::kFloat32);
    targets_ = torch::empty({batches * samples}, torch::kInt64);
    // Each binary record contains a label followed by three planar color channels.
    auto records = torch::empty({samples, 1 + pixels}, torch::kUInt8);
    for (int i = 0; i < batches; ++i) {
        const auto name = mode == Mode::kTrain ? "data_batch_" + std::to_string(i + 1) + ".bin" : "test_batch.bin";
        const auto path = std::filesystem::path(root) / name;
        std::ifstream input(path, std::ios::binary);
        TORCH_CHECK(input, "Cannot open ", path.string());
        input.read(reinterpret_cast<char*>(records.data_ptr<uint8_t>()), records.numel());
        TORCH_CHECK(input && input.peek() == EOF, "Invalid CIFAR-10 batch size in ", path.string());
        targets_.narrow(0, i * samples, samples).copy_(records.select(1, 0));
        images_.narrow(0, i * samples, samples)
            .copy_(records.narrow(1, 1, pixels).view({samples, 3, 32, 32})).div_(255);
    }
}

torch::data::Example<> CIFAR10::get(size_t index) {
    return {images_[index], targets_[index]};
}

torch::optional<size_t> CIFAR10::size() const { return images_.size(0); }
bool CIFAR10::is_train() const noexcept { return images_.size(0) == samples * train_batches; }
const torch::Tensor& CIFAR10::images() const { return images_; }
const torch::Tensor& CIFAR10::targets() const { return targets_; }
