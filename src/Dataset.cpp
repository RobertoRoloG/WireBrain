#include "../include/Dataset.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <limits>
#include <stdexcept>
#include <iostream>

void Dataset::shuffle() {
    std::random_device rd;
    std::mt19937 g(rd());
    
    // Algoritmo Fisher-Yates sincronizado para inputs y targets
    for (size_t i = inputs.size(); i > 1; --i) {
        size_t j = std::uniform_int_distribution<size_t>(0, i - 1)(g);
        std::swap(inputs[i - 1], inputs[j]);
        std::swap(targets[i - 1], targets[j]);
    }
}

DatasetParser::DatasetParser() : is_fit(false) {
    min_vals.resize(41, std::numeric_limits<double>::max());
    max_vals.resize(41, -std::numeric_limits<double>::max());
}

int DatasetParser::get_or_create_category(const std::string& val, std::unordered_map<std::string, int>& map) {
    auto it = map.find(val);
    if (it != map.end()) {
        return it->second;
    }
    int new_id = map.size();
    map[val] = new_id;
    return new_id;
}

static std::vector<std::string> split(const std::string& s, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) {
        tokens.push_back(token);
    }
    return tokens;
}

Dataset DatasetParser::parse(const std::string& filepath, bool fit_normalization, int limit) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + filepath);
    }

    Dataset dataset;
    std::string line;
    
    // Almacenamos temporalmente los datos antes de normalizarlos en bloque (si necesitamos ajustar estadísticas)
    struct RawSample {
        std::vector<double> features;
        double target;
    };
    std::vector<RawSample> raw_samples;

    // 1. Lectura del archivo y parseo inicial
    int count = 0;
    while (std::getline(file, line)) {
        if (limit > 0 && count >= limit) {
            break;
        }
        if (line.empty()) continue;

        std::vector<std::string> tokens = split(line, ',');
        // NSL-KDD típicamente tiene 43 columnas (las últimas dos son la etiqueta de clase y nivel de dificultad)
        if (tokens.size() < 42) {
            continue; // Línea inválida
        }

        std::vector<double> features(41, 0.0);

        // Mapear características
        for (int i = 0; i < 41; ++i) {
            if (i == 1) { // protocol_type (categórico)
                features[i] = get_or_create_category(tokens[i], protocol_map);
            } else if (i == 2) { // service (categórico)
                features[i] = get_or_create_category(tokens[i], service_map);
            } else if (i == 3) { // flag (categórico)
                features[i] = get_or_create_category(tokens[i], flag_map);
            } else { // numéricas
                try {
                    features[i] = std::stod(tokens[i]);
                } catch (...) {
                    features[i] = 0.0;
                }
            }
        }

        // Mapear target (etiqueta en col 42, tokens[41])
        // "normal" = 0.0, cualquier otra cosa (ataques) = 1.0
        double target_val = (tokens[41] == "normal") ? 0.0 : 1.0;

        raw_samples.push_back({features, target_val});
        count++;
    }
    file.close();

    if (raw_samples.empty()) {
        return dataset;
    }

    // 2. Si es entrenamiento (fit_normalization = true), calculamos min/max para las columnas numéricas
    if (fit_normalization && !is_fit) {
        for (const auto& sample : raw_samples) {
            for (int i = 0; i < 41; ++i) {
                // Saltar columnas categóricas en el análisis de límites continuos
                if (i == 1 || i == 2 || i == 3) continue;
                min_vals[i] = std::min(min_vals[i], sample.features[i]);
                max_vals[i] = std::max(max_vals[i], sample.features[i]);
            }
        }
        is_fit = true;
    }

    // 3. Normalizar todas las muestras
    for (const auto& sample : raw_samples) {
        Matrix in_mat(41, 1);
        
        for (int i = 0; i < 41; ++i) {
            if (i == 1) { // protocol_type
                double count = protocol_map.size();
                in_mat.at(i, 0) = count > 1 ? sample.features[i] / (count - 1.0) : 0.0;
            } else if (i == 2) { // service
                double count = service_map.size();
                in_mat.at(i, 0) = count > 1 ? sample.features[i] / (count - 1.0) : 0.0;
            } else if (i == 3) { // flag
                double count = flag_map.size();
                in_mat.at(i, 0) = count > 1 ? sample.features[i] / (count - 1.0) : 0.0;
            } else { // numéricas (Min-Max Scaling)
                double min_v = min_vals[i];
                double max_v = max_vals[i];
                double range = max_v - min_v;
                if (range > 1e-8) {
                    in_mat.at(i, 0) = (sample.features[i] - min_v) / range;
                } else {
                    in_mat.at(i, 0) = 0.0;
                }
            }
        }

        Matrix target_mat(1, 1);
        target_mat.at(0, 0) = sample.target;

        dataset.inputs.push_back(in_mat);
        dataset.targets.push_back(target_mat);
    }

    std::cout << "Parseado exitoso: " << dataset.inputs.size() << " muestras de " << filepath << std::endl;
    return dataset;
}

Matrix DatasetParser::parse_single_line(const std::string& line) {
    std::vector<std::string> tokens = split(line, ',');
    Matrix in_mat(41, 1);
    
    if (tokens.size() < 41) {
        return in_mat;
    }
    
    for (int i = 0; i < 41; ++i) {
        double val = 0.0;
        if (i == 1) { // protocol_type
            auto it = protocol_map.find(tokens[i]);
            int cat_id = (it != protocol_map.end()) ? it->second : 0;
            double count = protocol_map.size();
            in_mat.at(i, 0) = count > 1 ? static_cast<double>(cat_id) / (count - 1.0) : 0.0;
        } else if (i == 2) { // service
            auto it = service_map.find(tokens[i]);
            int cat_id = (it != service_map.end()) ? it->second : 0;
            double count = service_map.size();
            in_mat.at(i, 0) = count > 1 ? static_cast<double>(cat_id) / (count - 1.0) : 0.0;
        } else if (i == 3) { // flag
            auto it = flag_map.find(tokens[i]);
            int cat_id = (it != flag_map.end()) ? it->second : 0;
            double count = flag_map.size();
            in_mat.at(i, 0) = count > 1 ? static_cast<double>(cat_id) / (count - 1.0) : 0.0;
        } else { // numéricas
            try {
                val = std::stod(tokens[i]);
            } catch (...) {
                val = 0.0;
            }
            double min_v = min_vals[i];
            double max_v = max_vals[i];
            double range = max_v - min_v;
            if (range > 1e-8) {
                in_mat.at(i, 0) = (val - min_v) / range;
            } else {
                in_mat.at(i, 0) = 0.0;
            }
        }
    }
    return in_mat;
}

