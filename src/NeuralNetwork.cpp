#include "../include/NeuralNetwork.h"
#include <cmath>
#include <stdexcept>
#include <random>
#include <fstream>
#include <sstream>
#include <iomanip>

// Funciones de activación locales
static double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// Derivada de la sigmoide basada en el valor de activación ya calculado: f'(x) = f(x)*(1 - f(x))
static double sigmoid_derivative(double y) {
    return y * (1.0 - y);
}

// Función de activación ReLU (Rectified Linear Unit) para capas ocultas
static double relu(double x) {
    return x > 0.0 ? x : 0.0;
}

// Derivada de ReLU basada en el valor de activación calculado
static double relu_derivative(double y) {
    return y > 0.0 ? 1.0 : 0.0;
}

// Funciones auxiliares de álgebra lineal para NeuralNetwork
static Matrix transpose(const Matrix& m) {
    Matrix result(m.cols, m.rows);
    for (int r = 0; r < m.rows; ++r) {
        int r_m_cols = r * m.cols;
        for (int c = 0; c < m.cols; ++c) {
            result.data[c * m.rows + r] = m.data[r_m_cols + c];
        }
    }
    return result;
}

static Matrix subtract(const Matrix& a, const Matrix& b) {
    if (a.rows != b.rows || a.cols != b.cols) {
        throw std::invalid_argument("Dimension mismatch in matrix subtraction.");
    }
    Matrix result(a.rows, a.cols);
    for (size_t i = 0; i < a.data.size(); ++i) {
        result.data[i] = a.data[i] - b.data[i];
    }
    return result;
}

static Matrix hadamard(const Matrix& a, const Matrix& b) {
    if (a.rows != b.rows || a.cols != b.cols) {
        throw std::invalid_argument("Dimension mismatch in Hadamard product.");
    }
    Matrix result(a.rows, a.cols);
    for (size_t i = 0; i < a.data.size(); ++i) {
        result.data[i] = a.data[i] * b.data[i];
    }
    return result;
}

// Implementación de NeuralNetwork
NeuralNetwork::NeuralNetwork(const std::vector<int>& topology) : topology(topology) {
    int num_layers = topology.size();
    
    // Reservar espacio para las activaciones
    activations.resize(num_layers, Matrix(0, 0));

    std::random_device rd;
    std::mt19937 gen(rd());

    for (int i = 0; i < num_layers - 1; ++i) {
        int fan_in = topology[i];
        int fan_out = topology[i + 1];

        // Pesos: matriz de tamaño (fan_out x fan_in)
        Matrix w(fan_out, fan_in);
        // Inicialización Xavier/Glorot uniforme: rango [-limit, limit]
        double limit = std::sqrt(6.0 / (fan_in + fan_out));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& val : w.data) {
            val = dist(gen);
        }
        weights.push_back(w);
        weight_velocities.push_back(Matrix(fan_out, fan_in)); // Inicializar velocidad de pesos en 0

        // Sesgos: matriz de tamaño (fan_out x 1)
        Matrix b(fan_out, 1);
        std::uniform_real_distribution<double> dist_b(-0.1, 0.1);
        for (double& val : b.data) {
            val = dist_b(gen);
        }
        biases.push_back(b);
        bias_velocities.push_back(Matrix(fan_out, 1)); // Inicializar velocidad de sesgos en 0
    }
}

Matrix NeuralNetwork::feedforward(const Matrix& input) {
    // Asegurarse de que la entrada es una matriz columna
    if (input.cols != 1 || input.rows != topology[0]) {
        throw std::invalid_argument("Invalid input dimensions for feedforward.");
    }

    activations[0] = input;

    for (size_t i = 0; i < weights.size(); ++i) {
        // z_l = W_l * a_{l-1} + b_l
        Matrix z = Matrix::multiply(weights[i], activations[i]);
        z.add(biases[i]);
        
        // Aplicar ReLU en capas ocultas y Sigmoide exclusivamente en la capa de salida
        if (i < weights.size() - 1) {
            z.map(relu);
        } else {
            z.map(sigmoid);
        }
        activations[i + 1] = z;
    }

    return activations.back();
}

void NeuralNetwork::train(const Matrix& input, const Matrix& target, double learning_rate, double momentum) {
    if (target.cols != 1 || target.rows != topology.back()) {
        throw std::invalid_argument("Invalid target dimensions for training.");
    }

    // 1. Feedforward
    feedforward(input);

    int num_layers = topology.size();
    int num_transitions = weights.size();

    // Vectores para almacenar errores y deltas de cada capa
    std::vector<Matrix> errors(num_layers, Matrix(0, 0));
    std::vector<Matrix> deltas(num_layers, Matrix(0, 0));

    // 2. Calcular error y delta en la capa de salida (Sigmoide)
    errors[num_layers - 1] = subtract(target, activations[num_layers - 1]);
    
    Matrix d_act_out = activations[num_layers - 1];
    d_act_out.map(sigmoid_derivative);
    deltas[num_layers - 1] = hadamard(errors[num_layers - 1], d_act_out);

    // 3. Backpropagation del error para capas ocultas (ReLU)
    for (int i = num_transitions - 1; i > 0; --i) {
        Matrix w_t = transpose(weights[i]);
        errors[i] = Matrix::multiply(w_t, deltas[i + 1]);

        Matrix d_act_l = activations[i];
        d_act_l.map(relu_derivative);
        deltas[i] = hadamard(errors[i], d_act_l);
    }

    // 4. Actualización de pesos y sesgos con Momentum
    for (int i = 0; i < num_transitions; ++i) {
        Matrix act_t = transpose(activations[i]);
        Matrix grad_w = Matrix::multiply(deltas[i + 1], act_t);
        
        // v_w = momentum * v_w + learning_rate * grad_w
        // W = W + v_w
        for (size_t k = 0; k < weights[i].data.size(); ++k) {
            weight_velocities[i].data[k] = momentum * weight_velocities[i].data[k] + learning_rate * grad_w.data[k];
            weights[i].data[k] += weight_velocities[i].data[k];
        }

        // v_b = momentum * v_b + learning_rate * delta_{i+1}
        // B = B + v_b
        for (size_t k = 0; k < biases[i].data.size(); ++k) {
            bias_velocities[i].data[k] = momentum * bias_velocities[i].data[k] + learning_rate * deltas[i + 1].data[k];
            biases[i].data[k] += bias_velocities[i].data[k];
        }
    }
}

void NeuralNetwork::train_batch(const std::vector<Matrix>& batch_inputs, const std::vector<Matrix>& batch_targets, double learning_rate, double momentum) {
    if (batch_inputs.empty() || batch_inputs.size() != batch_targets.size()) return;

    int batch_size = batch_inputs.size();
    int num_layers = topology.size();
    int num_transitions = weights.size();

    // Acumuladores de gradientes para todo el minilote
    std::vector<Matrix> acc_grad_w;
    std::vector<Matrix> acc_grad_b;

    for (int i = 0; i < num_transitions; ++i) {
        acc_grad_w.push_back(Matrix(weights[i].rows, weights[i].cols));
        acc_grad_b.push_back(Matrix(biases[i].rows, biases[i].cols));
    }

    // 1. Acumular gradientes a lo largo de las muestras del lote
    for (int b = 0; b < batch_size; ++b) {
        feedforward(batch_inputs[b]);

        std::vector<Matrix> errors(num_layers, Matrix(0, 0));
        std::vector<Matrix> deltas(num_layers, Matrix(0, 0));

        // Capa de salida (Sigmoide)
        errors[num_layers - 1] = subtract(batch_targets[b], activations[num_layers - 1]);
        Matrix d_act_out = activations[num_layers - 1];
        d_act_out.map(sigmoid_derivative);
        deltas[num_layers - 1] = hadamard(errors[num_layers - 1], d_act_out);

        // Capas ocultas (ReLU)
        for (int i = num_transitions - 1; i > 0; --i) {
            Matrix w_t = transpose(weights[i]);
            errors[i] = Matrix::multiply(w_t, deltas[i + 1]);

            Matrix d_act_l = activations[i];
            d_act_l.map(relu_derivative);
            deltas[i] = hadamard(errors[i], d_act_l);
        }

        // Acumular gradiente de esta muestra
        for (int i = 0; i < num_transitions; ++i) {
            Matrix act_t = transpose(activations[i]);
            Matrix grad_w = Matrix::multiply(deltas[i + 1], act_t);
            acc_grad_w[i].add(grad_w);
            acc_grad_b[i].add(deltas[i + 1]);
        }
    }

    // 2. Aplicar la actualización de Momentum usando el promedio de gradientes del lote
    double inv_batch = 1.0 / batch_size;
    for (int i = 0; i < num_transitions; ++i) {
        for (size_t k = 0; k < weights[i].data.size(); ++k) {
            double avg_grad = acc_grad_w[i].data[k] * inv_batch;
            weight_velocities[i].data[k] = momentum * weight_velocities[i].data[k] + learning_rate * avg_grad;
            weights[i].data[k] += weight_velocities[i].data[k];
        }

        for (size_t k = 0; k < biases[i].data.size(); ++k) {
            double avg_grad = acc_grad_b[i].data[k] * inv_batch;
            bias_velocities[i].data[k] = momentum * bias_velocities[i].data[k] + learning_rate * avg_grad;
            biases[i].data[k] += bias_velocities[i].data[k];
        }
    }
}

bool NeuralNetwork::save_binary(const std::string& filepath) const {
    std::ofstream file(filepath, std::ios::out | std::ios::binary);
    if (!file.is_open()) return false;

    // 1. Escribir topologia
    int topology_size = topology.size();
    file.write(reinterpret_cast<const char*>(&topology_size), sizeof(topology_size));
    file.write(reinterpret_cast<const char*>(topology.data()), topology_size * sizeof(int));

    // 2. Escribir pesos
    int weights_size = weights.size();
    file.write(reinterpret_cast<const char*>(&weights_size), sizeof(weights_size));
    for (const auto& w : weights) {
        file.write(reinterpret_cast<const char*>(&w.rows), sizeof(w.rows));
        file.write(reinterpret_cast<const char*>(&w.cols), sizeof(w.cols));
        int data_size = w.data.size();
        file.write(reinterpret_cast<const char*>(&data_size), sizeof(data_size));
        file.write(reinterpret_cast<const char*>(w.data.data()), data_size * sizeof(double));
    }

    // 3. Escribir sesgos
    int biases_size = biases.size();
    file.write(reinterpret_cast<const char*>(&biases_size), sizeof(biases_size));
    for (const auto& b : biases) {
        file.write(reinterpret_cast<const char*>(&b.rows), sizeof(b.rows));
        file.write(reinterpret_cast<const char*>(&b.cols), sizeof(b.cols));
        int data_size = b.data.size();
        file.write(reinterpret_cast<const char*>(&data_size), sizeof(data_size));
        file.write(reinterpret_cast<const char*>(b.data.data()), data_size * sizeof(double));
    }

    file.close();
    return true;
}

bool NeuralNetwork::load_binary(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::in | std::ios::binary);
    if (!file.is_open()) return false;

    // 1. Leer topologia
    int topology_size = 0;
    file.read(reinterpret_cast<char*>(&topology_size), sizeof(topology_size));
    std::vector<int> file_topology(topology_size);
    file.read(reinterpret_cast<char*>(file_topology.data()), topology_size * sizeof(int));

    // Validar topologia compatible
    if (file_topology != topology) {
        file.close();
        return false;
    }

    // 2. Leer pesos
    int weights_size = 0;
    file.read(reinterpret_cast<char*>(&weights_size), sizeof(weights_size));
    if (weights_size != static_cast<int>(weights.size())) {
        file.close();
        return false;
    }
    for (auto& w : weights) {
        int r = 0, c = 0, d_size = 0;
        file.read(reinterpret_cast<char*>(&r), sizeof(r));
        file.read(reinterpret_cast<char*>(&c), sizeof(c));
        file.read(reinterpret_cast<char*>(&d_size), sizeof(d_size));
        if (r != w.rows || c != w.cols || d_size != static_cast<int>(w.data.size())) {
            file.close();
            return false;
        }
        file.read(reinterpret_cast<char*>(w.data.data()), d_size * sizeof(double));
    }

    // 3. Leer sesgos
    int biases_size = 0;
    file.read(reinterpret_cast<char*>(&biases_size), sizeof(biases_size));
    if (biases_size != static_cast<int>(biases.size())) {
        file.close();
        return false;
    }
    for (auto& b : biases) {
        int r = 0, c = 0, d_size = 0;
        file.read(reinterpret_cast<char*>(&r), sizeof(r));
        file.read(reinterpret_cast<char*>(&c), sizeof(c));
        file.read(reinterpret_cast<char*>(&d_size), sizeof(d_size));
        if (r != b.rows || c != b.cols || d_size != static_cast<int>(b.data.size())) {
            file.close();
            return false;
        }
        file.read(reinterpret_cast<char*>(b.data.data()), d_size * sizeof(double));
    }

    file.close();
    return true;
}

bool NeuralNetwork::save_json(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) return false;

    std::ostringstream ss;
    ss << "{\n";
    ss << "  \"topology\": [";
    for (size_t i = 0; i < topology.size(); ++i) {
        ss << topology[i];
        if (i < topology.size() - 1) ss << ", ";
    }
    ss << "],\n";

    ss << "  \"layers\": [\n";
    for (size_t l = 0; l < weights.size(); ++l) {
        ss << "    {\n";
        ss << "      \"layer_index\": " << l + 1 << ",\n";
        
        // Pesos
        ss << "      \"weights\": [\n";
        const auto& w = weights[l];
        for (int r = 0; r < w.rows; ++r) {
            ss << "        [";
            for (int c = 0; c < w.cols; ++c) {
                ss << std::fixed << std::setprecision(8) << w.data[r * w.cols + c];
                if (c < w.cols - 1) ss << ", ";
            }
            ss << "]";
            if (r < w.rows - 1) ss << ",\n";
            else ss << "\n";
        }
        ss << "      ],\n";

        // Sesgos
        ss << "      \"biases\": [\n";
        const auto& b = biases[l];
        for (int r = 0; r < b.rows; ++r) {
            ss << "        [" << std::fixed << std::setprecision(8) << b.data[r] << "]";
            if (r < b.rows - 1) ss << ",\n";
            else ss << "\n";
        }
        ss << "      ]\n";

        ss << "    }";
        if (l < weights.size() - 1) ss << ",\n";
        else ss << "\n";
    }
    ss << "  ]\n";
    ss << "}\n";

    file << ss.str();
    file.close();
    return true;
}
