#include "../include/Matrix.h"
#include "../include/NeuralNetwork.h"
#include "../include/Dataset.h"
#include <iostream>
#include <vector>

void evaluate_performance(const Dataset& dataset, NeuralNetwork& nn) {
    int tp = 0, fp = 0, tn = 0, fn = 0;

    for (size_t i = 0; i < dataset.inputs.size(); ++i) {
        Matrix out = nn.feedforward(dataset.inputs[i]);
        double target = dataset.targets[i].at(0, 0);
        double prediction = out.at(0, 0);
        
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

    double accuracy = static_cast<double>(tp + tn) / dataset.inputs.size();
    double precision = (tp + fp) > 0 ? static_cast<double>(tp) / (tp + fp) : 0.0;
    double recall = (tp + fn) > 0 ? static_cast<double>(tp) / (tp + fn) : 0.0;
    double f1_score = (precision + recall) > 0 ? 2.0 * (precision * recall) / (precision + recall) : 0.0;

    std::cout << "\n=== Reporte de Metricas de Clasificacion ===" << std::endl;
    std::cout << "Verdaderos Positivos (TP): " << tp << std::endl;
    std::cout << "Falsos Positivos (FP):     " << fp << std::endl;
    std::cout << "Falsos Negativos (FN):     " << fn << std::endl;
    std::cout << "Verdaderos Negativos (TN): " << tn << std::endl;
    std::cout << "--------------------------------------------" << std::endl;
    std::cout << "Accuracy (Exactitud):      " << accuracy * 100.0 << " %" << std::endl;
    std::cout << "Precision (Precision):     " << precision * 100.0 << " %" << std::endl;
    std::cout << "Recall (Sensibilidad):     " << recall * 100.0 << " %" << std::endl;
    std::cout << "F1-Score:                  " << f1_score * 100.0 << " %" << std::endl;
}

double calculate_accuracy(const Dataset& dataset, NeuralNetwork& nn) {
    int correct = 0;
    if (dataset.inputs.empty()) return 0.0;
    for (size_t i = 0; i < dataset.inputs.size(); ++i) {
        Matrix out = nn.feedforward(dataset.inputs[i]);
        double target = dataset.targets[i].at(0, 0);
        double prediction = out.at(0, 0);
        
        bool actual = (target >= 0.5);
        bool predicted = (prediction >= 0.5);
        if (actual == predicted) {
            correct++;
        }
    }
    return static_cast<double>(correct) / dataset.inputs.size();
}

int main() {
    std::cout << "=== Test del Parser y Preprocesador del Dataset NSL-KDD ===" << std::endl;

    DatasetParser parser;
    Dataset train_data;
    Dataset val_data;

    std::cout << "Cargando datasets reales completos..." << std::endl;
    try {
        // Cargar 100% de las 125,973 muestras de entrenamiento (limit = -1)
        train_data = parser.parse("kdd_train.csv", true, -1);
        // Cargar 100% de las 22,544 muestras de prueba/validación externa (limit = -1)
        val_data = parser.parse("kdd_test.csv", false, -1);
    } catch (const std::exception& e) {
        std::cerr << "Error al cargar el dataset: " << e.what() << std::endl;
        return 1;
    }

    if (train_data.inputs.empty() || val_data.inputs.empty()) {
        std::cerr << "Error: El dataset de entrenamiento o validacion esta vacio." << std::endl;
        return 1;
    }

    std::cout << "\n--- Resumen de Datasets Cargados ---" << std::endl;
    std::cout << "Muestras de Entrenamiento: " << train_data.inputs.size() << std::endl;
    std::cout << "Muestras de Validacion:    " << val_data.inputs.size() << std::endl;
    std::cout << "Input Dimensions:          " << train_data.inputs[0].rows << "x" << train_data.inputs[0].cols << std::endl;
    std::cout << "Target Dimensions:         " << train_data.targets[0].rows << "x" << train_data.targets[0].cols << std::endl;

    // 2. Crear red neuronal multicapa profunda para NIDS (41 -> 32 -> 16 -> 1)
    std::cout << "\n=== Inicializando Red Neuronal NIDS Profunda (41 -> 32 -> 16 -> 1) ===" << std::endl;
    std::vector<int> topology = {41, 32, 16, 1};
    NeuralNetwork nn(topology);

    // 3. Entrenar por Épocas completas usando Mini-Batch SGD
    int total_epochs = 10;
    int batch_size = 128;
    double learning_rate = 0.05;
    double momentum = 0.9;
    
    std::cout << "\n=== Iniciando Entrenamiento Masivo (Mini-Batch SGD | batch_size=" << batch_size << ") ===" << std::endl;
    std::cout << "Epoca\t\tMSE (Train)\tTrain Acc\tVal Acc (22,544 test)" << std::endl;
    std::cout << "----------------------------------------------------------------------" << std::endl;

    size_t num_train = train_data.inputs.size();

    for (int epoch = 1; epoch <= total_epochs; ++epoch) {
        // Mezclar dataset antes de cada época para aleatoriedad en los lotes
        train_data.shuffle();

        // Procesar en minilotes
        for (size_t i = 0; i < num_train; i += batch_size) {
            size_t end_idx = std::min(i + batch_size, num_train);
            
            std::vector<Matrix> batch_inputs(train_data.inputs.begin() + i, train_data.inputs.begin() + end_idx);
            std::vector<Matrix> batch_targets(train_data.targets.begin() + i, train_data.targets.begin() + end_idx);

            nn.train_batch(batch_inputs, batch_targets, learning_rate, momentum);
        }

        // Evaluar progreso al final de cada Época completa
        double total_error = 0.0;
        size_t mse_samples = std::min(num_train, size_t(2000));
        for (size_t i = 0; i < mse_samples; ++i) {
            Matrix out = nn.feedforward(train_data.inputs[i]);
            double diff = train_data.targets[i].at(0, 0) - out.at(0, 0);
            total_error += diff * diff;
        }
        double mse = total_error / mse_samples;
        
        double train_acc = calculate_accuracy(train_data, nn);
        double val_acc = calculate_accuracy(val_data, nn);

        std::cout << "Epoca " << epoch << "\t\t" << mse << "\t\t" << train_acc * 100.0 << " %\t\t" << val_acc * 100.0 << " %" << std::endl;
    }

    // 4. Evaluación de métricas finales sobre las 22,544 muestras de validación externa
    std::cout << "\n=== EVALUACION FINAL SOBRE EL 100% DEL DATASET DE VALIDACION EXTERNA (22,544 Muestras) ===" << std::endl;
    evaluate_performance(val_data, nn);

    // 5. Guardar modelo entrenado
    nn.save_binary("model_weights.bin");
    nn.save_json("model_weights.json");
    std::cout << "\nModelo guardado en disco de forma binaria (model_weights.bin) y JSON (model_weights.json)." << std::endl;

    return 0;
}
