#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include "Matrix.h"
#include <vector>
#include <string>

class NeuralNetwork {
public:
    std::vector<int> topology;
    std::vector<Matrix> weights;
    std::vector<Matrix> biases;
    std::vector<Matrix> weight_velocities;
    std::vector<Matrix> bias_velocities;
    std::vector<Matrix> activations;

    NeuralNetwork(const std::vector<int>& topology);
    Matrix feedforward(const Matrix& input);
    void train(const Matrix& input, const Matrix& target, double learning_rate, double momentum = 0.9);
    void train_batch(const std::vector<Matrix>& batch_inputs, const std::vector<Matrix>& batch_targets, double learning_rate, double momentum = 0.9);

    bool save_binary(const std::string& filepath) const;
    bool load_binary(const std::string& filepath);
    bool save_json(const std::string& filepath) const;
};

#endif
