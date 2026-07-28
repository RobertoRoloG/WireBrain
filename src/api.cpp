#include "../include/NeuralNetwork.h"
#include "../include/Dataset.h"
#include <iostream>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// Crear instancia de la red neuronal en el heap y devolver su puntero
EXPORT NeuralNetwork* create_network(const int* topology, int topology_size) {
    std::vector<int> top(topology, topology + topology_size);
    return new NeuralNetwork(top);
}

// Destruir la instancia de la red neuronal de forma segura
EXPORT void destroy_network(NeuralNetwork* net) {
    if (net) {
        delete net;
    }
}

// Realizar un paso de entrenamiento (SGD) pasando datos planos (punteros a doubles)
EXPORT void train_network(NeuralNetwork* net, const double* input_data, const double* target_data, double learning_rate, double momentum) {
    if (!net) return;
    int input_size = net->topology.front();
    int target_size = net->topology.back();

    // Crear matrices temporales para alimentar a la red
    Matrix input(input_size, 1);
    for (int i = 0; i < input_size; ++i) {
        input.data[i] = input_data[i];
    }

    Matrix target(target_size, 1);
    for (int i = 0; i < target_size; ++i) {
        target.data[i] = target_data[i];
    }

    net->train(input, target, learning_rate, momentum);
}

// Realizar una inferencia (feedforward) y copiar el resultado al array de salida proporcionado
EXPORT void predict_network(NeuralNetwork* net, const double* input_data, double* output_data) {
    if (!net) return;
    int input_size = net->topology.front();
    int target_size = net->topology.back();

    Matrix input(input_size, 1);
    for (int i = 0; i < input_size; ++i) {
        input.data[i] = input_data[i];
    }

    Matrix output = net->feedforward(input);
    for (int i = 0; i < target_size; ++i) {
        output_data[i] = output.data[i];
    }
}

// Evaluar un conjunto de datos (lote) y reportar las métricas de clasificación en un array
EXPORT void evaluate_network(NeuralNetwork* net, const double* inputs_flat, const double* targets_flat, int num_samples, double* metrics_out) {
    if (!net) return;
    int input_size = net->topology.front();
    int target_size = net->topology.back();

    int tp = 0, fp = 0, tn = 0, fn = 0;

    for (int i = 0; i < num_samples; ++i) {
        // Cargar inputs para la muestra i
        Matrix input(input_size, 1);
        for (int j = 0; j < input_size; ++j) {
            input.data[j] = inputs_flat[i * input_size + j];
        }

        // Ejecutar feedforward
        Matrix output = net->feedforward(input);
        double prediction = output.data[0];

        // Target esperado para la muestra i (asumiendo target_size = 1 para clasificacion binaria)
        double target = targets_flat[i * target_size];

        bool actual = (target >= 0.5);
        bool predicted = (prediction >= 0.5);

        if (actual && predicted) {
            tp++;
        } else if (!actual && predicted) {
            fp++;
        } else if (!actual && !predicted) {
            tn++;
        } else if (actual && !predicted) {
            fn++;
        }
    }

    double accuracy = static_cast<double>(tp + tn) / num_samples;
    double precision = (tp + fp) > 0 ? static_cast<double>(tp) : 0.0;
    if (precision > 0) {
        precision /= (tp + fp);
    }
    double recall = (tp + fn) > 0 ? static_cast<double>(tp) : 0.0;
    if (recall > 0) {
        recall /= (tp + fn);
    }
    double f1_score = (precision + recall) > 0 ? 2.0 * (precision * recall) / (precision + recall) : 0.0;

    metrics_out[0] = accuracy;
    metrics_out[1] = precision;
    metrics_out[2] = recall;
    metrics_out[3] = f1_score;
}

// Guardar el modelo en formato binario
EXPORT bool save_network_binary(NeuralNetwork* net, const char* filepath) {
    if (!net || !filepath) return false;
    return net->save_binary(std::string(filepath));
}

// Cargar el modelo en formato binario
EXPORT bool load_network_binary(NeuralNetwork* net, const char* filepath) {
    if (!net || !filepath) return false;
    return net->load_binary(std::string(filepath));
}

// Guardar el modelo en formato JSON
EXPORT bool save_network_json(NeuralNetwork* net, const char* filepath) {
    if (!net || !filepath) return false;
    return net->save_json(std::string(filepath));
}

// Inicializar el motor de inferencia cargando los pesos binarios pre-entrenados
EXPORT NeuralNetwork* init_inference_engine(const char* binary_filepath) {
    std::vector<int> topology = {41, 32, 16, 1};
    NeuralNetwork* net = new NeuralNetwork(topology);
    if (!net->load_binary(std::string(binary_filepath))) {
        delete net;
        return nullptr;
    }
    return net;
}

// Clasificar un único paquete de red (41 características) en microsegundos
EXPORT int classify_packet(NeuralNetwork* net, const double* features_41) {
    if (!net || !features_41) return -1;
    Matrix input(41, 1);
    for (int i = 0; i < 41; ++i) {
        input.data[i] = features_41[i];
    }
    Matrix output = net->feedforward(input);
    double prediction = output.data[0];
    return (prediction >= 0.5) ? 1 : 0;
}

// Crear e inicializar el preprocesador C++ con el dataset de entrenamiento
EXPORT DatasetParser* create_parser_and_fit(const char* train_filepath) {
    DatasetParser* parser = new DatasetParser();
    try {
        // Ajustar min/max y mapas usando el archivo de entrenamiento (usando limit = -1)
        parser->parse(std::string(train_filepath), true, -1);
    } catch (...) {
        // Fallback silencioso
    }
    return parser;
}

// Destruir el preprocesador
EXPORT void destroy_parser(DatasetParser* parser) {
    if (parser) {
        delete parser;
    }
}

// Preprocesar y clasificar un paquete a partir de una línea de texto CSV directamente en C++
EXPORT double predict_raw_packet(NeuralNetwork* net, DatasetParser* parser, const char* csv_line) {
    if (!net || !parser || !csv_line) return -1.0;
    
    Matrix input = parser->parse_single_line(std::string(csv_line));
    if (input.data.empty()) return -1.0;
    
    Matrix output = net->feedforward(input);
    return output.data[0];
}

