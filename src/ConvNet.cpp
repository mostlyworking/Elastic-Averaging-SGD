#include "convnet.h"


ConvNetImpl::ConvNetImpl(int64_t num_classes, int64_t num_channels, int64_t image_size) {
  // Each 5x5 convolution removes four pixels before 2x2 pooling.
  const auto side = ((image_size - 4) / 2 - 4) / 2;
  conv1 = torch::nn::Sequential(
    torch::nn::Conv2d(torch::nn::Conv2dOptions(num_channels, 30, 5).stride(1)),
    torch::nn::ReLU(),
    torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2))
  );
  conv2 = torch::nn::Sequential(
    torch::nn::Conv2d(torch::nn::Conv2dOptions(30, 40, 5).stride(1)),
    torch::nn::ReLU(),
    torch::nn::BatchNorm2d(40),
    torch::nn::MaxPool2d(torch::nn::MaxPool2dOptions(2).stride(2))
  );
  fc1 = torch::nn::Sequential(
    torch::nn::Linear(40 * side * side, 700),
    torch::nn::ReLU()
  );
  fc2 = torch::nn::Sequential(
    torch::nn::Linear(700, num_classes)
  );
  register_module("conv1", conv1);
  register_module("conv2", conv2);
  register_module("fc1", fc1);
  register_module("fc2", fc2);
}
torch::Tensor ConvNetImpl::forward(torch::Tensor x) {
  x = conv1->forward(x);
  x = conv2->forward(x);
  x = x.flatten(1);
  x = fc1->forward(x);
  return fc2->forward(x);
}
